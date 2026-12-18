from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class FrankaSequenceDataset(Dataset):
    """Sliding-window imitation-learning dataset for Franka Push-Block episodes.

    Returns `(obs_window, action_chunk, action_is_pad)` with shapes:
        - `obs_window`: `[n_obs_steps, obs_dim]` (or `[obs_dim]` when `n_obs_steps == 1`)
        - `action_chunk`: `[horizon, action_dim]`
        - `action_is_pad`: `[horizon]` (bool mask)
    """

    def __init__(
        self,
        npz_path: Path | str,
        *,
        horizon: int = 16,
        n_obs_steps: int = 2,
    ):
        super().__init__()
        self.path = Path(npz_path)
        self.horizon = int(horizon)
        self.n_obs_steps = int(n_obs_steps)

        data = np.load(self.path)
        self.obs_flat = torch.from_numpy(data["obs"].astype(np.float32))
        self.actions_flat = torch.from_numpy(data["actions"].astype(np.float32))
        self.episode_ends = data["episode_ends"].astype(np.int64)

        self.obs_dim = int(self.obs_flat.shape[-1])
        self.action_dim = int(self.actions_flat.shape[-1])

        # Precompute (ep_start, ep_end, t) indices for every valid timestep.
        self.indices: list[tuple[int, int, int]] = []
        start = 0
        for end in self.episode_ends:
            end_i = int(end)
            for t in range(start, end_i):
                self.indices.append((start, end_i, t))
            start = end_i

    @property
    def all_obs(self) -> Tensor:
        return self.obs_flat

    @property
    def all_actions(self) -> Tensor:
        return self.actions_flat

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        ep_start, ep_end, t = self.indices[idx]

        # Build observation history window [t - To + 1, ..., t], clamping at ep_start.
        if self.n_obs_steps == 1:
            obs_win = self.obs_flat[t]
        else:
            obs_ids = [max(ep_start, t - self.n_obs_steps + 1 + k) for k in range(self.n_obs_steps)]
            obs_win = self.obs_flat[obs_ids]

        # Build future action chunk [t, ..., t + H - 1], padding with last action past ep_end.
        act_ids = []
        is_pad = torch.zeros(self.horizon, dtype=torch.bool)
        for k in range(self.horizon):
            pos = t + k
            if pos >= ep_end:
                act_ids.append(ep_end - 1)
                is_pad[k] = True
            else:
                act_ids.append(pos)
        action_chunk = self.actions_flat[act_ids]
        return obs_win, action_chunk, is_pad
