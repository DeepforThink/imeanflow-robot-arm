from __future__ import annotations

from collections import deque

import torch
from torch import Tensor, nn

from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.model import BCTransformer, FlowMatchingTransformer, IMeanFlowTransformer
from imeanflow_robotics.normalizer import LinearNormalizer


class _ActionChunkPolicyMixin:
    """Shared observation-history and action-queue logic for receding-horizon control."""

    config: IMeanFlowConfig
    normalizer: LinearNormalizer
    _action_queue: deque[Tensor]
    _obs_queue: deque[Tensor]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device  # type: ignore[attr-defined]

    def reset(self) -> None:
        self._action_queue.clear()
        self._obs_queue.clear()

    def fit_normalizer(self, obs: Tensor, actions: Tensor) -> None:
        self.normalizer.fit(obs, actions)

    def _prepare_obs_for_select(self, obs: Tensor) -> Tensor:
        """Accept [obs_dim], [1, obs_dim], or [1, To, obs_dim] and maintain obs history."""
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        if self.config.n_obs_steps == 1:
            return obs
        if obs.ndim == 3:
            return obs
        # obs has shape [B, obs_dim]; push into history deque and pad initial frames.
        if not self._obs_queue:
            for _ in range(self.config.n_obs_steps):
                self._obs_queue.append(obs)
        else:
            self._obs_queue.append(obs)
        return torch.stack(list(self._obs_queue), dim=1)

    @torch.no_grad()
    def select_action(self, obs: Tensor, num_steps: int | None = None) -> Tensor:
        """Return one executable action, caching generated chunks internally."""
        obs_in = self._prepare_obs_for_select(obs)
        if not self._action_queue:
            chunk = self.sample_action_chunk(obs_in, num_steps=num_steps)[  # type: ignore[attr-defined]
                :, : self.config.n_action_steps
            ]
            self._action_queue.extend(chunk.transpose(0, 1))
        return self._action_queue.popleft()


class IMeanFlowPolicy(_ActionChunkPolicyMixin, nn.Module):
    """Conditional no-CFG iMeanFlow policy for robotic arm action chunks."""

    algo_name = "imeanflow"

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        self.normalizer = LinearNormalizer(config.obs_dim, config.action_dim)
        self.model = IMeanFlowTransformer(config)
        self._action_queue: deque[Tensor] = deque(maxlen=config.n_action_steps)
        self._obs_queue: deque[Tensor] = deque(maxlen=config.n_obs_steps)

    def sample_timesteps(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """Sample t >= r, with a fraction of r = t samples for local flow anchoring."""
        rnd_t = torch.randn(batch_size, device=device)
        rnd_r = torch.randn(batch_size, device=device)
        t = torch.sigmoid(rnd_t * self.config.p_std + self.config.p_mean)
        r = torch.sigmoid(rnd_r * self.config.p_std + self.config.p_mean)
        t, r = torch.maximum(t, r), torch.minimum(t, r)

        if self.config.ratio < 1.0:
            local_mask = torch.rand(batch_size, device=device) < (1.0 - self.config.ratio)
            r = torch.where(local_mask, t, r)
        return t, r

    def compute_loss(
        self,
        obs: Tensor,
        actions: Tensor,
        action_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute the no-CFG iMeanFlow training objective.

        Key fixes over naive interval-only implementations:
        1. Explicit `(t, h=t-r)` conditioning in `u(z_t, t, h, obs)` so JVP
           computes the true total derivative `du/dt = d_z u * v + d_t u + d_h u`.
        2. Consistent instantaneous `v_head` supervision at `h = 0` — matching
           both `v_tangent` and `sample_action_chunk_flow` at inference time,
           while avoiding a redundant third forward pass.
        """
        batch_size = actions.shape[0]
        device = actions.device

        obs_norm = self.normalizer.normalize_obs(obs)
        actions_norm = self.normalizer.normalize_action(actions)

        t, r = self.sample_timesteps(batch_size, device)
        noise = torch.randn_like(actions_norm)
        z = (1.0 - t[:, None, None]) * actions_norm + t[:, None, None] * noise
        v_target = noise - actions_norm

        # Auxiliary instantaneous velocity at h = 0:
        # used both for v_loss (with grad) and as detached JVP tangent direction.
        h0 = torch.zeros_like(t)
        _, v_pred = self.model(z, t, h0, obs_norm, compute_u=False, compute_v=True)
        assert v_pred is not None
        v_tangent = v_pred.detach()

        def u_func(z_arg: Tensor, t_arg: Tensor, r_arg: Tensor) -> Tensor:
            h_arg = t_arg - r_arg
            u_arg, _ = self.model(
                z_arg, t_arg, h_arg, obs_norm, compute_u=True, compute_v=False
            )
            assert u_arg is not None
            return u_arg

        dtdt = torch.ones_like(t)
        drdt = torch.zeros_like(r)
        u_pred, dudt = torch.func.jvp(
            u_func,
            (z, t, r),
            (v_tangent, dtdt, drdt),
        )
        v_compound = u_pred + (t - r)[:, None, None] * dudt.detach()

        loss_u_sq = (v_compound - v_target).pow(2)
        loss_v_sq = (v_pred - v_target).pow(2)

        if action_is_pad is not None:
            valid = (~action_is_pad).unsqueeze(-1)
            loss_u_sq = loss_u_sq * valid
            loss_v_sq = loss_v_sq * valid
            valid_count = valid.float().sum().clamp_min(1.0) * actions_norm.shape[-1]
            raw_mse_u = loss_u_sq.sum() / valid_count
            raw_mse_v = loss_v_sq.sum() / valid_count
        else:
            raw_mse_u = loss_u_sq.mean()
            raw_mse_v = loss_v_sq.mean()

        loss_u_per_sample = loss_u_sq.sum(dim=(1, 2))
        loss_v_per_sample = loss_v_sq.sum(dim=(1, 2))

        if self.config.norm_p > 0:
            loss_u = (
                loss_u_per_sample
                / (loss_u_per_sample.detach() + self.config.norm_eps).pow(self.config.norm_p)
            ).mean()
            loss_v = (
                loss_v_per_sample
                / (loss_v_per_sample.detach() + self.config.norm_eps).pow(self.config.norm_p)
            ).mean()
        else:
            loss_u = loss_u_per_sample.mean()
            loss_v = loss_v_per_sample.mean()

        loss = loss_u + self.config.v_loss_weight * loss_v
        metrics = {
            "loss": loss.detach(),
            "loss_u": loss_u.detach(),
            "loss_v": loss_v.detach(),
            "mse_u": raw_mse_u.detach(),
            "mse_v": raw_mse_v.detach(),
            "mean_h": (t - r).mean().detach(),
        }
        return loss, metrics

    @torch.no_grad()
    def sample_action_chunk(
        self,
        obs: Tensor,
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        """Generate a full action chunk using few-step interval-average Euler integration."""
        self.eval()
        obs_norm = self.normalizer.normalize_obs(obs)
        batch_size = obs_norm.shape[0]
        num_steps = num_steps or self.config.num_inference_steps
        if noise is None:
            z = torch.randn(
                batch_size,
                self.config.horizon,
                self.config.action_dim,
                device=obs_norm.device,
                dtype=obs_norm.dtype,
            )
        else:
            z = noise.to(device=obs_norm.device, dtype=obs_norm.dtype)

        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=obs_norm.device, dtype=obs_norm.dtype)
        for i in range(num_steps):
            t_cur = t_steps[i].expand(batch_size)
            h = (t_steps[i] - t_steps[i + 1]).expand(batch_size)
            u, _ = self.model(z, t_cur, h, obs_norm, compute_u=True, compute_v=False)
            assert u is not None
            z = z - h[:, None, None] * u
        return self.normalizer.unnormalize_action(z)

    @torch.no_grad()
    def sample_action_chunk_flow(
        self,
        obs: Tensor,
        noise: Tensor | None = None,
        num_steps: int = 16,
    ) -> Tensor:
        """Multi-step Flow-Matching sampler using the auxiliary instantaneous v-head (h=0)."""
        self.eval()
        obs_norm = self.normalizer.normalize_obs(obs)
        batch_size = obs_norm.shape[0]
        if noise is None:
            z = torch.randn(
                batch_size,
                self.config.horizon,
                self.config.action_dim,
                device=obs_norm.device,
                dtype=obs_norm.dtype,
            )
        else:
            z = noise.to(device=obs_norm.device, dtype=obs_norm.dtype)

        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=obs_norm.device, dtype=obs_norm.dtype)
        h0 = torch.zeros(batch_size, device=obs_norm.device, dtype=obs_norm.dtype)
        for i in range(num_steps):
            t_cur = t_steps[i].expand(batch_size)
            dt = t_steps[i] - t_steps[i + 1]
            _, v = self.model(z, t_cur, h0, obs_norm, compute_u=False, compute_v=True)
            assert v is not None
            z = z - dt * v
        return self.normalizer.unnormalize_action(z)


class FlowMatchingPolicy(_ActionChunkPolicyMixin, nn.Module):
    """Standard conditional Flow Matching baseline with identical Transformer depth/width."""

    algo_name = "flow_matching"

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        self.normalizer = LinearNormalizer(config.obs_dim, config.action_dim)
        self.model = FlowMatchingTransformer(config)
        self._action_queue: deque[Tensor] = deque(maxlen=config.n_action_steps)
        self._obs_queue: deque[Tensor] = deque(maxlen=config.n_obs_steps)

    def sample_timesteps(self, batch_size: int, device: torch.device) -> Tensor:
        rnd_t = torch.randn(batch_size, device=device)
        return torch.sigmoid(rnd_t * self.config.p_std + self.config.p_mean)

    def compute_loss(
        self,
        obs: Tensor,
        actions: Tensor,
        action_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        batch_size = actions.shape[0]
        device = actions.device

        obs_norm = self.normalizer.normalize_obs(obs)
        actions_norm = self.normalizer.normalize_action(actions)

        t = self.sample_timesteps(batch_size, device)
        noise = torch.randn_like(actions_norm)
        z = (1.0 - t[:, None, None]) * actions_norm + t[:, None, None] * noise
        v_target = noise - actions_norm

        v_pred = self.model(z, t, obs_norm)
        loss_sq = (v_pred - v_target).pow(2)

        if action_is_pad is not None:
            valid = (~action_is_pad).unsqueeze(-1)
            loss_sq = loss_sq * valid
            valid_count = valid.float().sum().clamp_min(1.0) * actions_norm.shape[-1]
            raw_mse = loss_sq.sum() / valid_count
        else:
            raw_mse = loss_sq.mean()

        loss = raw_mse
        metrics = {
            "loss": loss.detach(),
            "mse_v": raw_mse.detach(),
        }
        return loss, metrics

    @torch.no_grad()
    def sample_action_chunk(
        self,
        obs: Tensor,
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        self.eval()
        obs_norm = self.normalizer.normalize_obs(obs)
        batch_size = obs_norm.shape[0]
        num_steps = num_steps or self.config.num_inference_steps
        if noise is None:
            z = torch.randn(
                batch_size,
                self.config.horizon,
                self.config.action_dim,
                device=obs_norm.device,
                dtype=obs_norm.dtype,
            )
        else:
            z = noise.to(device=obs_norm.device, dtype=obs_norm.dtype)

        t_steps = torch.linspace(1.0, 0.0, num_steps + 1, device=obs_norm.device, dtype=obs_norm.dtype)
        for i in range(num_steps):
            t_cur = t_steps[i].expand(batch_size)
            dt = t_steps[i] - t_steps[i + 1]
            v = self.model(z, t_cur, obs_norm)
            z = z - dt * v
        return self.normalizer.unnormalize_action(z)


class BCPolicy(_ActionChunkPolicyMixin, nn.Module):
    """Deterministic MSE Behavior Cloning baseline (1-NFE) with matched Transformer depth."""

    algo_name = "bc"

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        self.normalizer = LinearNormalizer(config.obs_dim, config.action_dim)
        self.model = BCTransformer(config)
        self._action_queue: deque[Tensor] = deque(maxlen=config.n_action_steps)
        self._obs_queue: deque[Tensor] = deque(maxlen=config.n_obs_steps)

    def compute_loss(
        self,
        obs: Tensor,
        actions: Tensor,
        action_is_pad: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        obs_norm = self.normalizer.normalize_obs(obs)
        actions_norm = self.normalizer.normalize_action(actions)
        pred_norm = self.model(obs_norm)
        loss_sq = (pred_norm - actions_norm).pow(2)

        if action_is_pad is not None:
            valid = (~action_is_pad).unsqueeze(-1)
            loss_sq = loss_sq * valid
            valid_count = valid.float().sum().clamp_min(1.0) * actions_norm.shape[-1]
            loss = loss_sq.sum() / valid_count
        else:
            loss = loss_sq.mean()
        return loss, {"loss": loss.detach(), "mse_a": loss.detach()}

    @torch.no_grad()
    def sample_action_chunk(
        self,
        obs: Tensor,
        noise: Tensor | None = None,
        num_steps: int | None = None,
    ) -> Tensor:
        del noise, num_steps  # Deterministic 1-pass regression baseline.
        self.eval()
        obs_norm = self.normalizer.normalize_obs(obs)
        pred_norm = self.model(obs_norm)
        return self.normalizer.unnormalize_action(pred_norm)

