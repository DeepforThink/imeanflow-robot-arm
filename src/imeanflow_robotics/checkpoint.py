from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import torch

from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.ema import EMAModel
from imeanflow_robotics.policy import BCPolicy, FlowMatchingPolicy, IMeanFlowPolicy

PolicyType = IMeanFlowPolicy | FlowMatchingPolicy | BCPolicy


def build_policy(algo: str, config: IMeanFlowConfig) -> PolicyType:
    if algo == "imeanflow":
        return IMeanFlowPolicy(config)
    if algo == "flow_matching":
        return FlowMatchingPolicy(config)
    if algo == "bc":
        return BCPolicy(config)
    raise ValueError(f"Unknown policy algorithm: {algo!r}")


def save_policy_checkpoint(
    path: Path,
    policy: PolicyType,
    *,
    ema: EMAModel | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save policy weights (plus optional EMA weights and metadata)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "algo": policy.algo_name,
        "config": asdict(policy.config),
        "model": policy.state_dict(),
    }
    if ema is not None:
        payload["ema_model"] = ema.shadow.state_dict()
        payload["ema_step"] = ema.step
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_policy_checkpoint(
    path: Path,
    device: str = "cpu",
    *,
    use_ema: bool = True,
) -> tuple[PolicyType, dict[str, Any]]:
    """Load an `IMeanFlowPolicy` or `FlowMatchingPolicy` checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    algo = checkpoint.get("algo", "imeanflow")
    valid_fields = {f.name for f in fields(IMeanFlowConfig)}
    raw_cfg = {k: v for k, v in checkpoint["config"].items() if k in valid_fields}
    config = IMeanFlowConfig(**raw_cfg)
    policy = build_policy(algo, config).to(device)
    state_dict = checkpoint["ema_model"] if (use_ema and "ema_model" in checkpoint) else checkpoint["model"]
    policy.load_state_dict(state_dict, strict=True)
    policy.eval()
    return policy, checkpoint
