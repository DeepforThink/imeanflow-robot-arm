from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class SmoothnessMetrics:
    """Action smoothness metrics over an executed trajectory."""

    mean_step_norm: float
    mean_accel_sq: float


@dataclass(frozen=True)
class LatencyMetrics:
    """Wall-clock inference latency for action-chunk generation."""

    mean_ms: float
    std_ms: float
    chunk_hz: float
    action_hz: float


def resolve_device(preferred: str = "auto", require_jvp: bool = False) -> str:
    """Select the best available PyTorch device.

    On Apple Silicon (M-series), MPS accelerates inference and standard Flow
    Matching, while forward-mode `torch.func.jvp` can be slower or unsupported
    for certain ops depending on the PyTorch build. When `require_jvp=True` and
    `preferred == "auto"`, we prefer CUDA, then CPU (unless MPS is explicitly
    requested).
    """
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if not require_jvp and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def compute_action_smoothness(trajectory: np.ndarray | Tensor) -> SmoothnessMetrics:
    """Compute first-order step magnitude and second-order jerk/acceleration proxy.

    Args:
        trajectory: Array of shape [T, action_dim].
    """
    arr = trajectory.detach().cpu().numpy() if isinstance(trajectory, Tensor) else np.asarray(trajectory)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return SmoothnessMetrics(mean_step_norm=0.0, mean_accel_sq=0.0)
    vel = np.diff(arr, axis=0)
    accel = np.diff(vel, axis=0)
    mean_step_norm = float(np.linalg.norm(vel, axis=-1).mean())
    mean_accel_sq = float(np.sum(accel**2, axis=-1).mean())
    return SmoothnessMetrics(mean_step_norm=mean_step_norm, mean_accel_sq=mean_accel_sq)


@torch.no_grad()
def measure_inference_latency(
    policy,
    obs: Tensor,
    num_steps: int,
    warmup: int = 5,
    repeats: int = 30,
) -> LatencyMetrics:
    """Benchmark wall-clock latency of `policy.sample_action_chunk`."""
    policy.eval()
    device = policy.device
    obs = obs.to(device)
    for _ in range(warmup):
        policy.sample_action_chunk(obs, num_steps=num_steps)
    _sync_device(device)

    timings_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        policy.sample_action_chunk(obs, num_steps=num_steps)
        _sync_device(device)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std())
    chunk_hz = 1000.0 / max(mean_ms, 1e-6)
    action_hz = chunk_hz * policy.config.n_action_steps
    return LatencyMetrics(
        mean_ms=mean_ms,
        std_ms=std_ms,
        chunk_hz=chunk_hz,
        action_hz=action_hz,
    )
