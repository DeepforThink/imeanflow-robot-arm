from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn


class EMAModel:
    """Exponential Moving Average tracker for policy weights.

    Few-step flow models (1-2 NFE) are notably sensitive to late-stage SGD noise.
    Tracking an EMA shadow copy stabilizes sampling accuracy and smoothness.
    """

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.step = 0
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        # Warmup decay schedule so early steps track fast-moving weights.
        decay = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters(), strict=True):
            s_param.data.lerp_(m_param.data, 1.0 - decay)
        for s_buf, m_buf in zip(self.shadow.buffers(), model.buffers(), strict=True):
            s_buf.data.copy_(m_buf.data)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "step": self.step,
            "shadow": self.shadow.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.step = int(state["step"])
        self.shadow.load_state_dict(state["shadow"])
