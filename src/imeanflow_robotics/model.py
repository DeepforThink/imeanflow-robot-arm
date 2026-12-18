from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.time_embedding import TimestepEmbedder


class Mlp(nn.Module):
    def __init__(self, hidden_dim: int, mlp_ratio: float):
        super().__init__()
        inner_dim = int(hidden_dim * mlp_ratio)
        self.fc1 = nn.Linear(hidden_dim, inner_dim)
        self.fc2 = nn.Linear(inner_dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SelfAttention(nn.Module):
    """Manual attention implementation compatible with torch.func.jvp."""

    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = self.head_dim**-0.5
        weights = torch.matmul(q * scale, k.transpose(-2, -1))
        weights = torch.softmax(weights, dim=-1)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).reshape(batch, seq_len, self.hidden_dim)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = SelfAttention(hidden_dim, num_heads)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = Mlp(hidden_dim, mlp_ratio)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class IMeanFlowTransformer(nn.Module):
    """Observation-conditioned Transformer with shared trunk and u/v action heads.

    Supports both explicit dual-time conditioning `(t, h=t-r)` (default, critical
    for low-dimensional robotic action spaces) and interval-only `h_only` mode
    (retained for controlled ablation studies).
    """

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim

        self.action_in = nn.Linear(config.action_dim, hidden_dim)
        self.obs_in = nn.Linear(config.obs_dim, hidden_dim)
        self.h_in = TimestepEmbedder(hidden_dim)
        self.t_in = TimestepEmbedder(hidden_dim) if config.t_conditioning == "th" else None

        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, hidden_dim) * 0.02)
        self.obs_pos = nn.Parameter(torch.randn(1, config.n_obs_steps, hidden_dim) * 0.02)
        self.h_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.t_token = (
            nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            if config.t_conditioning == "th"
            else None
        )

        shared_layers = max(1, config.num_layers - 2)
        head_layers = max(1, config.num_layers - shared_layers)

        self.shared = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(shared_layers)
            ]
        )
        self.u_head = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(head_layers)
            ]
        )
        self.v_head = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(head_layers)
            ]
        )

        self.u_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, config.action_dim))
        self.v_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, config.action_dim))

        nn.init.zeros_(self.u_out[-1].weight)
        nn.init.zeros_(self.u_out[-1].bias)
        nn.init.zeros_(self.v_out[-1].weight)
        nn.init.zeros_(self.v_out[-1].bias)

    def _encode_obs(self, obs: Tensor) -> Tensor:
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
        if obs.shape[1] != self.config.n_obs_steps:
            raise ValueError(
                f"Expected obs sequence length {self.config.n_obs_steps}, got {obs.shape[1]}"
            )
        return self.obs_in(obs) + self.obs_pos

    def forward(
        self,
        noisy_actions: Tensor,
        t: Tensor,
        h: Tensor,
        obs: Tensor,
        *,
        compute_u: bool = True,
        compute_v: bool = True,
    ) -> tuple[Tensor | None, Tensor | None]:
        """Predict average velocity u and/or instantaneous velocity v.

        Args:
            noisy_actions: Tensor with shape [B, H, A].
            t: Current flow time in [0, 1], shape [B].
            h: Interval length t - r in [0, 1], shape [B].
            obs: Observation tensor, shape [B, obs_dim] or [B, To, obs_dim].
            compute_u: Whether to evaluate the interval-average velocity head.
            compute_v: Whether to evaluate the auxiliary instantaneous head.
        """
        batch_size = noisy_actions.shape[0]

        action_tokens = self.action_in(noisy_actions) + self.action_pos
        obs_tokens = self._encode_obs(obs)
        h_tokens = self.h_token.expand(batch_size, -1, -1) + self.h_in(h).unsqueeze(1)

        if self.t_in is not None and self.t_token is not None:
            t_tokens = self.t_token.expand(batch_size, -1, -1) + self.t_in(t).unsqueeze(1)
            prefix = [obs_tokens, t_tokens, h_tokens]
        else:
            prefix = [obs_tokens, h_tokens]

        action_start = sum(tok.shape[1] for tok in prefix)
        seq = torch.cat([*prefix, action_tokens], dim=1)
        for layer in self.shared:
            seq = layer(seq)

        u: Tensor | None = None
        v: Tensor | None = None
        if compute_u:
            u_seq = seq
            for layer in self.u_head:
                u_seq = layer(u_seq)
            u = self.u_out(u_seq[:, action_start:])
        if compute_v:
            v_seq = seq
            for layer in self.v_head:
                v_seq = layer(v_seq)
            v = self.v_out(v_seq[:, action_start:])
        return u, v


class FlowMatchingTransformer(nn.Module):
    """Standard conditional Flow Matching Transformer with matched depth/width.

    Used as a controlled baseline alongside `IMeanFlowTransformer` so any
    latency vs. success-rate gap is attributable to the training objective
    rather than backbone differences.
    """

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim

        self.action_in = nn.Linear(config.action_dim, hidden_dim)
        self.obs_in = nn.Linear(config.obs_dim, hidden_dim)
        self.t_in = TimestepEmbedder(hidden_dim)

        self.action_pos = nn.Parameter(torch.randn(1, config.horizon, hidden_dim) * 0.02)
        self.obs_pos = nn.Parameter(torch.randn(1, config.n_obs_steps, hidden_dim) * 0.02)
        self.t_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.v_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, config.action_dim))
        nn.init.zeros_(self.v_out[-1].weight)
        nn.init.zeros_(self.v_out[-1].bias)

    def forward(self, noisy_actions: Tensor, t: Tensor, obs: Tensor) -> Tensor:
        batch_size = noisy_actions.shape[0]
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
        if obs.shape[1] != self.config.n_obs_steps:
            raise ValueError(
                f"Expected obs sequence length {self.config.n_obs_steps}, got {obs.shape[1]}"
            )

        action_tokens = self.action_in(noisy_actions) + self.action_pos
        obs_tokens = self.obs_in(obs) + self.obs_pos
        t_tokens = self.t_token.expand(batch_size, -1, -1) + self.t_in(t).unsqueeze(1)

        action_start = obs_tokens.shape[1] + 1
        seq = torch.cat([obs_tokens, t_tokens, action_tokens], dim=1)
        for layer in self.blocks:
            seq = layer(seq)
        return self.v_out(seq[:, action_start:])


class BCTransformer(nn.Module):
    """Deterministic Behavior Cloning Transformer baseline with matched depth/width.

    Predicts an action chunk directly from observations via MSE regression (1-NFE).
    On multimodal obstacle-avoidance data, deterministic regression averages left
    and right modes and drives into the obstacle, motivating generative policies.
    """

    def __init__(self, config: IMeanFlowConfig):
        super().__init__()
        self.config = config
        hidden_dim = config.hidden_dim

        self.obs_in = nn.Linear(config.obs_dim, hidden_dim)
        self.obs_pos = nn.Parameter(torch.randn(1, config.n_obs_steps, hidden_dim) * 0.02)
        self.action_queries = nn.Parameter(torch.randn(1, config.horizon, hidden_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_dim, config.num_heads, config.mlp_ratio, config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, config.action_dim))

    def forward(self, obs: Tensor) -> Tensor:
        batch_size = obs.shape[0]
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)
        if obs.shape[1] != self.config.n_obs_steps:
            raise ValueError(
                f"Expected obs sequence length {self.config.n_obs_steps}, got {obs.shape[1]}"
            )

        obs_tokens = self.obs_in(obs) + self.obs_pos
        queries = self.action_queries.expand(batch_size, -1, -1)
        action_start = obs_tokens.shape[1]
        seq = torch.cat([obs_tokens, queries], dim=1)
        for layer in self.blocks:
            seq = layer(seq)
        return self.out(seq[:, action_start:])

