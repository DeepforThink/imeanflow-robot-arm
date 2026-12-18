"""Train iMeanFlow, Flow Matching, or deterministic BC on Franka Push-Block data."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import build_policy, save_policy_checkpoint
from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.ema import EMAModel
from imeanflow_robotics.franka_dataset import FrankaSequenceDataset
from imeanflow_robotics.metrics import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Franka Push-Block policy.")
    parser.add_argument("--data", type=Path, default=Path("data/franka_obstacle_push.npz"))
    parser.add_argument("--algo", choices=("imeanflow", "flow_matching", "bc"), default="imeanflow")
    parser.add_argument("--t-conditioning", choices=("th", "h_only"), default="th")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--n-action-steps", type=int, default=6)
    parser.add_argument("--n-obs-steps", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=160)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--norm-p", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--eval-nfe", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device, require_jvp=(args.algo == "imeanflow"))

    if args.output is None:
        suffix = f"_{args.t_conditioning}" if args.algo == "imeanflow" else ""
        args.output = Path(f"checkpoints/franka_{args.algo}{suffix}.pt")

    raw_npz = np.load(args.data)
    with_obstacle = bool(raw_npz["with_obstacle"]) if "with_obstacle" in raw_npz else True

    dataset = FrankaSequenceDataset(
        args.data,
        horizon=args.horizon,
        n_obs_steps=args.n_obs_steps,
    )
    n_train = int(0.92 * len(dataset))
    train_set, val_set = random_split(
        dataset,
        [n_train, len(dataset) - n_train],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    config = IMeanFlowConfig(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        n_obs_steps=args.n_obs_steps,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        t_conditioning=args.t_conditioning,
        norm_p=args.norm_p,
        use_ema=True,
        ema_decay=args.ema_decay,
        num_inference_steps=1 if args.algo == "bc" else args.eval_nfe,
    )
    policy = build_policy(args.algo, config).to(device)
    policy.fit_normalizer(dataset.all_obs, dataset.all_actions)
    ema = EMAModel(policy, decay=config.ema_decay)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    iterator = iter(train_loader)
    progress = tqdm(range(1, args.steps + 1), desc=f"franka {args.algo} ({device})")
    for step in progress:
        try:
            obs, actions, pad = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            obs, actions, pad = next(iterator)

        obs = obs.to(device)
        actions = actions.to(device)
        pad = pad.to(device)

        policy.train()
        loss, metrics = policy.compute_loss(obs, actions, pad)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        ema.update(policy)

        if step % args.log_every == 0 or step == args.steps:
            eval_policy = ema.shadow
            eval_policy.eval()
            val_sq = 0.0
            val_count = 0
            eval_steps = 1 if args.algo == "bc" else args.eval_nfe
            with torch.no_grad():
                for v_obs, v_act, v_pad in val_loader:
                    v_obs = v_obs.to(device)
                    v_act = v_act.to(device)
                    v_pad = v_pad.to(device)
                    pred = eval_policy.sample_action_chunk(v_obs, num_steps=eval_steps)
                    valid = (~v_pad).unsqueeze(-1).float()
                    val_sq += ((pred - v_act).pow(2) * valid).sum().item()
                    val_count += int(valid.sum().item()) * v_act.shape[-1]
            val_mse = val_sq / max(val_count, 1)
            entry = {
                "step": float(step),
                "loss": float(metrics["loss"].item()),
                "val_mse": float(val_mse),
                "lr": float(scheduler.get_last_lr()[0]),
            }
            if "mse_u" in metrics:
                entry["mse_u"] = float(metrics["mse_u"].item())
            if "mse_v" in metrics:
                entry["mse_v"] = float(metrics["mse_v"].item())
            history.append(entry)
            progress.set_postfix(loss=f"{entry['loss']:.4f}", val_mse=f"{val_mse:.5f}")

    elapsed = time.perf_counter() - t_start
    save_policy_checkpoint(
        args.output,
        policy,
        ema=ema,
        extra={
            "train_steps": args.steps,
            "train_seconds": elapsed,
            "history": history,
            "dataset_path": str(args.data),
            "with_obstacle": with_obstacle,
        },
    )
    hist_path = args.output.with_suffix(".history.json")
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"saved checkpoint to {args.output} ({elapsed:.1f}s)")
    print(f"saved training history to {hist_path}")


if __name__ == "__main__":
    main()
