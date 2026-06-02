"""Quick NFE sweep on the synthetic arm dataset.

Trains one policy with a fixed seed, then reports held-out action-chunk
reconstruction MSE at several inference step counts (NFE). Uses ONLY the public
policy API (compute_loss / sample_action_chunk), so it runs unchanged on both
the original and the corrected implementation -> a clean before/after.

A correct MeanFlow should give low MSE even at NFE=1 and stay stable as NFE
grows. A broken few-step model typically shows high MSE at low NFE.
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.data import SyntheticArmDataset
from imeanflow_robotics.policy import IMeanFlowPolicy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", type=str, default="run")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cpu"

    cfg = IMeanFlowConfig(obs_dim=9, action_dim=6, horizon=16, n_action_steps=8,
                          hidden_dim=128, num_layers=4, num_heads=4)
    train_set = SyntheticArmDataset(num_samples=4096, obs_dim=cfg.obs_dim,
                                    action_dim=cfg.action_dim, horizon=cfg.horizon, seed=42)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)

    policy = IMeanFlowPolicy(cfg).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    it = iter(loader)
    policy.train()
    for step in range(1, args.steps + 1):
        try:
            obs, actions, pad = next(it)
        except StopIteration:
            it = iter(loader)
            obs, actions, pad = next(it)
        loss, _ = policy.compute_loss(obs, actions, pad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()

    # Held-out evaluation set (different seed).
    val = SyntheticArmDataset(num_samples=512, obs_dim=cfg.obs_dim,
                              action_dim=cfg.action_dim, horizon=cfg.horizon, seed=123)
    obs = val.obs.to(device)
    target = val.actions.to(device)

    policy.eval()
    print(f"\n[{args.tag}] held-out action-chunk MSE vs NFE (seed={args.seed}, steps={args.steps})")
    print(f"{'NFE':>5} | {'chunk MSE':>12} | {'first-act MSE':>14}")
    print("-" * 38)
    # Fix the sampling noise across NFE so the comparison is apples-to-apples.
    g = torch.Generator(device=device).manual_seed(7)
    noise = torch.randn(obs.shape[0], cfg.horizon, cfg.action_dim, generator=g)
    with torch.no_grad():
        for nfe in (1, 2, 4, 8, 16):
            pred = policy.sample_action_chunk(obs, noise=noise.clone(), num_steps=nfe)
            mse = torch.nn.functional.mse_loss(pred, target).item()
            mse0 = torch.nn.functional.mse_loss(pred[:, 0], target[:, 0]).item()
            print(f"{nfe:>5} | {mse:>12.5f} | {mse0:>14.5f}")


if __name__ == "__main__":
    main()
