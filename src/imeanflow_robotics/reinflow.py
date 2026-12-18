from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from imeanflow_robotics.policy import IMeanFlowPolicy


@dataclass
class ReinFlowConfig:
    """Configuration for few-step ReinFlow online PPO fine-tuning."""

    num_steps: int = 2
    sigma_start: float = 0.055
    sigma_end: float = 0.025
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.12
    vf_coef: float = 0.5
    ref_anchor_coef: float = 1.5
    target_kl: float = 0.006
    max_grad_norm: float = 0.5
    policy_lr: float = 6.0e-6
    critic_lr: float = 3.0e-4
    ppo_epochs: int = 3
    minibatch_size: int = 128


class ObsValueCritic(nn.Module):
    """State-value critic V(obs) over flattened normalized observation history."""

    def __init__(self, obs_dim: int, n_obs_steps: int, hidden_dim: int = 192):
        super().__init__()
        in_dim = obs_dim * n_obs_steps
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs_norm: Tensor) -> Tensor:
        flat = obs_norm.reshape(obs_norm.shape[0], -1)
        return self.net(flat).squeeze(-1)


def _gaussian_log_prob(x: Tensor, mean: Tensor, sigma: float) -> Tensor:
    """Exact diagonal Gaussian log-probability summed over (horizon, action_dim)."""
    var = sigma * sigma
    log_scale = math.log(sigma)
    per_elem = -0.5 * ((x - mean).pow(2) / var + math.log(2.0 * math.pi)) - log_scale
    return per_elem.sum(dim=(-2, -1))


class ReinFlowPolicy(nn.Module):
    """Stochastic K-step denoising-chain wrapper enabling exact-log-prob PPO on iMeanFlow.

    Because iMeanFlow generates an action chunk in K=2 steps, we inject small
    Gaussian exploration noise at each denoising step:

        mu_k = z_k - h_k * u_theta(z_k, t_k, h_k, obs)
        z_{k+1} ~ N(mu_k, sigma_k^2 I)

    The joint log-probability of the entire K-step chain `(z_1, ..., z_K)` given
    `(z_0, obs)` has a closed-form Gaussian expression, enabling direct end-to-end
    PPO updates without expensive ODE divergence estimation.
    """

    def __init__(self, policy: IMeanFlowPolicy, num_steps: int = 2):
        super().__init__()
        self.policy = policy
        self.num_steps = int(num_steps)

    def _step_schedule(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.linspace(1.0, 0.0, self.num_steps + 1, device=device, dtype=dtype)

    @torch.no_grad()
    def sample_chain(
        self,
        obs: Tensor,
        *,
        sigma: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample a stochastic K-step denoising chain and return (action_chunk, chain_zs, log_prob).

        Args:
            obs: Raw observation tensor `[B, obs_dim]` or `[B, To, obs_dim]`.
            sigma: Exploration noise standard deviation in normalized action space.

        Returns:
            action_chunk: Unnormalized action chunk `[B, H, A]`.
            chain_zs: Full latent chain `[B, K+1, H, A]` from noise `z_0` to output `z_K`.
            log_prob: Joint chain log-probability `[B]`.
        """
        self.policy.eval()
        obs_norm = self.policy.normalizer.normalize_obs(obs)
        batch_size = obs_norm.shape[0]
        device = obs_norm.device
        dtype = obs_norm.dtype

        z = torch.randn(
            batch_size,
            self.policy.config.horizon,
            self.policy.config.action_dim,
            device=device,
            dtype=dtype,
        )
        t_steps = self._step_schedule(device, dtype)
        chain: list[Tensor] = [z]
        total_lp = torch.zeros(batch_size, device=device, dtype=dtype)

        for k in range(self.num_steps):
            t_cur = t_steps[k].expand(batch_size)
            h = (t_steps[k] - t_steps[k + 1]).expand(batch_size)
            u, _ = self.policy.model(z, t_cur, h, obs_norm, compute_u=True, compute_v=False)
            assert u is not None
            mean = z - h[:, None, None] * u
            if sigma > 0.0:
                z_next = mean + sigma * torch.randn_like(mean)
                # Score executed prefix on the final step to focus credit assignment.
                if k == self.num_steps - 1:
                    n_exec = self.policy.config.n_action_steps
                    lp = _gaussian_log_prob(z_next[:, :n_exec], mean[:, :n_exec], sigma)
                else:
                    lp = _gaussian_log_prob(z_next, mean, sigma)
                total_lp = total_lp + lp
            else:
                z_next = mean
            z = z_next
            chain.append(z)

        chain_zs = torch.stack(chain, dim=1)
        action_chunk = self.policy.normalizer.unnormalize_action(z)
        return action_chunk, chain_zs, total_lp

    def evaluate_chain(
        self,
        obs: Tensor,
        chain_zs: Tensor,
        *,
        sigma: float,
    ) -> tuple[Tensor, list[Tensor]]:
        """Re-evaluate joint chain log-probability with gradients for PPO updates.

        Args:
            obs: Raw observation tensor `[B, obs_dim]` or `[B, To, obs_dim]`.
            chain_zs: Stored latent chain `[B, K+1, H, A]`.
            sigma: Exploration noise std matching the rollout collection step.

        Returns:
            log_prob: Exact joint log-probability `[B]` (differentiable w.r.t. policy params).
            u_preds: List of K predicted velocity tensors `[B, H, A]` (for reference KL anchoring).
        """
        obs_norm = self.policy.normalizer.normalize_obs(obs)
        batch_size = obs_norm.shape[0]
        device = obs_norm.device
        dtype = obs_norm.dtype

        t_steps = self._step_schedule(device, dtype)
        total_lp = torch.zeros(batch_size, device=device, dtype=dtype)
        u_preds: list[Tensor] = []

        for k in range(self.num_steps):
            z_k = chain_zs[:, k]
            z_next = chain_zs[:, k + 1]
            t_cur = t_steps[k].expand(batch_size)
            h = (t_steps[k] - t_steps[k + 1]).expand(batch_size)
            u, _ = self.policy.model(z_k, t_cur, h, obs_norm, compute_u=True, compute_v=False)
            assert u is not None
            u_preds.append(u)
            mean = z_k - h[:, None, None] * u
            if k == self.num_steps - 1:
                n_exec = self.policy.config.n_action_steps
                lp = _gaussian_log_prob(z_next[:, :n_exec], mean[:, :n_exec], sigma)
            else:
                lp = _gaussian_log_prob(z_next, mean, sigma)
            total_lp = total_lp + lp

        return total_lp, u_preds


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Compute Generalized Advantage Estimation (GAE) over flattened episode transitions."""
    n = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros((), device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(n)):
        next_non_terminal = 1.0 - dones[t]
        next_value = values[t + 1] if (t + 1 < n and dones[t] < 0.5) else torch.zeros_like(values[t])
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        gae = delta + gamma * gae_lambda * next_non_terminal * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns
