from __future__ import annotations

import argparse
from pathlib import Path

import torch

from imeanflow_robotics.checkpoint import load_policy_checkpoint
from imeanflow_robotics.data import SyntheticArmDataset
from imeanflow_robotics.metrics import measure_inference_latency, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained iMeanFlow / FlowMatching checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/imeanflow_synthetic.pt"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device, require_jvp=False)
    policy, _ = load_policy_checkpoint(args.checkpoint, device=device, use_ema=not args.no_ema)
    dataset = SyntheticArmDataset(
        num_samples=256,
        obs_dim=policy.config.obs_dim,
        action_dim=policy.config.action_dim,
        horizon=policy.config.horizon,
        seed=123,
    )

    obs = dataset.obs.to(device)
    target = dataset.actions.to(device)
    nfe = args.num_steps or policy.config.num_inference_steps
    with torch.no_grad():
        pred = policy.sample_action_chunk(obs, num_steps=nfe)
        mse = torch.nn.functional.mse_loss(pred, target).item()
        first_action_mse = torch.nn.functional.mse_loss(pred[:, 0], target[:, 0]).item()

    latency = measure_inference_latency(policy, obs[:1], num_steps=nfe, warmup=5, repeats=30)
    print(f"algo: {policy.algo_name} | device: {device} | NFE: {nfe}")
    print(f"full chunk MSE: {mse:.6f}")
    print(f"first action MSE: {first_action_mse:.6f}")
    print(f"single-chunk latency: {latency.mean_ms:.2f} +/- {latency.std_ms:.2f} ms ({latency.chunk_hz:.1f} chunks/s)")
    print("sample predicted action[0, :3]:")
    print(pred[0, :3].cpu())


if __name__ == "__main__":
    main()
