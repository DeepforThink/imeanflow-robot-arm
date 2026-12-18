from __future__ import annotations

import torch
from torch import Tensor, nn


class LinearNormalizer(nn.Module):
    """Min-max normalizer mapping observations and actions to [-1, 1].

    Stored as registered buffers inside the policy module so normalization stats
    are automatically saved and restored with model checkpoints. Before `fit()`
    is called, it acts as an identity transform for backward compatibility with
    unit tests and synthetic smoke scripts.
    """

    def __init__(self, obs_dim: int, action_dim: int, eps: float = 1e-4):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.eps = eps

        self.register_buffer("obs_min", torch.full((obs_dim,), -1.0))
        self.register_buffer("obs_max", torch.full((obs_dim,), 1.0))
        self.register_buffer("action_min", torch.full((action_dim,), -1.0))
        self.register_buffer("action_max", torch.full((action_dim,), 1.0))
        self.register_buffer("is_fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(self, obs: Tensor, actions: Tensor) -> None:
        """Fit per-dimension min/max bounds from training observations and actions."""
        obs_flat = obs.reshape(-1, self.obs_dim).float()
        act_flat = actions.reshape(-1, self.action_dim).float()

        obs_min = obs_flat.amin(dim=0)
        obs_max = obs_flat.amax(dim=0)
        act_min = act_flat.amin(dim=0)
        act_max = act_flat.amax(dim=0)

        # Prevent division by zero on near-constant dimensions.
        obs_span = (obs_max - obs_min).clamp_min(self.eps)
        act_span = (act_max - act_min).clamp_min(self.eps)

        self.obs_min.copy_(obs_min.to(self.obs_min.device))
        self.obs_max.copy_((obs_min + obs_span).to(self.obs_max.device))
        self.action_min.copy_(act_min.to(self.action_min.device))
        self.action_max.copy_((act_min + act_span).to(self.action_max.device))
        self.is_fitted.fill_(True)

    def normalize_obs(self, obs: Tensor) -> Tensor:
        if not bool(self.is_fitted.item()):
            return obs
        span = (self.obs_max - self.obs_min).clamp_min(self.eps)
        return 2.0 * (obs - self.obs_min) / span - 1.0

    def normalize_action(self, actions: Tensor) -> Tensor:
        if not bool(self.is_fitted.item()):
            return actions
        span = (self.action_max - self.action_min).clamp_min(self.eps)
        return 2.0 * (actions - self.action_min) / span - 1.0

    def unnormalize_action(self, actions_norm: Tensor) -> Tensor:
        if not bool(self.is_fitted.item()):
            return actions_norm
        span = (self.action_max - self.action_min).clamp_min(self.eps)
        return 0.5 * (actions_norm + 1.0) * span + self.action_min
