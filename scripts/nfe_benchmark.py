"""Controlled NFE ablation benchmark on the synthetic arm dataset.

Compares three matched policies (identical Transformer depth/width, dataset,
normalizer, EMA, and evaluation noise) across NFE in {1, 2, 4, 8, 16}:

1. `imeanflow_th`     : Fixed iMeanFlow with explicit `(t, h)` conditioning and h=0 v-head.
2. `imeanflow_h_only` : Ablation with interval-only `h` conditioning (original formulation).
3. `flow_matching`    : Standard conditional Flow Matching baseline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import build_policy
from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.data import SyntheticArmDataset
from imeanflow_robotics.ema import EMAModel
from imeanflow_robotics.metrics import measure_inference_latency, resolve_device


def train_variant(
    algo: str,
    t_conditioning: str,
    train_set: SyntheticArmDataset,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
):
    torch.manual_seed(seed)
    cfg = IMeanFlowConfig(
        obs_dim=9,
        action_dim=6,
        horizon=16,
        n_action_steps=8,
        hidden_dim=128,
        num_layers=4,
        num_heads=4,
        t_conditioning=t_conditioning,
        norm_p=0.5,
        use_ema=True,
        ema_decay=0.99,
    )
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    policy = build_policy(algo, cfg).to(device)
    policy.fit_normalizer(train_set.obs, train_set.actions)
    ema = EMAModel(policy, decay=cfg.ema_decay)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    it = iter(loader)
    policy.train()
    for _ in range(steps):
        try:
            obs, actions, pad = next(it)
        except StopIteration:
            it = iter(loader)
            obs, actions, pad = next(it)
        obs = obs.to(device)
        actions = actions.to(device)
        pad = pad.to(device)
        loss, _ = policy.compute_loss(obs, actions, pad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        sched.step()
        ema.update(policy)

    eval_policy = ema.shadow
    eval_policy.eval()
    return eval_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled NFE ablation on synthetic arm data.")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device, require_jvp=True)
    train_set = SyntheticArmDataset(num_samples=4096, obs_dim=9, action_dim=6, horizon=16, seed=42)
    val_set = SyntheticArmDataset(num_samples=512, obs_dim=9, action_dim=6, horizon=16, seed=123)
    obs = val_set.obs.to(device)
    target = val_set.actions.to(device)

    g = torch.Generator(device="cpu").manual_seed(7)
    noise = torch.randn(obs.shape[0], 16, 6, generator=g).to(device)

    variants = [
        ("imeanflow_th", "imeanflow", "th"),
        ("imeanflow_h_only", "imeanflow", "h_only"),
        ("flow_matching", "flow_matching", "th"),
    ]

    print(f"Running NFE ablation on device={device}, steps={args.steps}, seed={args.seed}")
    for label, algo, t_cond in variants:
        policy = train_variant(
            algo=algo,
            t_conditioning=t_cond,
            train_set=train_set,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=device,
        )
        print(f"\n[{label}] held-out action-chunk MSE vs NFE")
        print(f"{'NFE':>5} | {'chunk MSE':>11} | {'first-act MSE':>13} | {'latency (ms)':>12}")
        print("-" * 52)
        with torch.no_grad():
            for nfe in (1, 2, 4, 8, 16):
                pred = policy.sample_action_chunk(obs, noise=noise.clone(), num_steps=nfe)
                mse = torch.nn.functional.mse_loss(pred, target).item()
                mse0 = torch.nn.functional.mse_loss(pred[:, 0], target[:, 0]).item()
                lat = measure_inference_latency(policy, obs[:1], num_steps=nfe, warmup=3, repeats=15)
                print(f"{nfe:>5} | {mse:>11.5f} | {mse0:>13.5f} | {lat.mean_ms:>12.2f}")


if __name__ == "__main__":
    main()
