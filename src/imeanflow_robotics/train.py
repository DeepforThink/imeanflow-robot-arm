from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from imeanflow_robotics.checkpoint import build_policy, save_policy_checkpoint
from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.data import SyntheticArmDataset
from imeanflow_robotics.ema import EMAModel
from imeanflow_robotics.metrics import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train iMeanFlow or Flow Matching on synthetic arm data.")
    parser.add_argument("--algo", choices=("imeanflow", "flow_matching"), default="imeanflow")
    parser.add_argument("--t-conditioning", choices=("th", "h_only"), default="th")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/imeanflow_synthetic.pt"))
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-inference-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device, require_jvp=(args.algo == "imeanflow"))

    config = IMeanFlowConfig(
        obs_dim=9,
        action_dim=6,
        horizon=16,
        n_action_steps=8,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        t_conditioning=args.t_conditioning,
        num_inference_steps=args.num_inference_steps,
    )
    dataset = SyntheticArmDataset(
        obs_dim=config.obs_dim, action_dim=config.action_dim, horizon=config.horizon
    )
    n_train = int(0.9 * len(dataset))
    train_set, val_set = random_split(
        dataset, [n_train, len(dataset) - n_train], generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    policy = build_policy(args.algo, config).to(device)
    train_indices = train_set.indices
    policy.fit_normalizer(dataset.obs[train_indices], dataset.actions[train_indices])
    ema = EMAModel(policy, decay=config.ema_decay) if config.use_ema else None

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))

    iterator = iter(train_loader)
    progress = tqdm(range(1, args.steps + 1), desc=f"training {args.algo} ({device})")
    for step in progress:
        try:
            obs, actions, action_is_pad = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            obs, actions, action_is_pad = next(iterator)

        obs = obs.to(device)
        actions = actions.to(device)
        action_is_pad = action_is_pad.to(device)

        policy.train()
        loss, metrics = policy.compute_loss(obs, actions, action_is_pad)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(policy)

        if step % 20 == 0 or step == args.steps:
            postfix = {"loss": f"{metrics['loss'].item():.4f}"}
            if "mse_u" in metrics:
                postfix["mse_u"] = f"{metrics['mse_u'].item():.4f}"
            if "mse_v" in metrics:
                postfix["mse_v"] = f"{metrics['mse_v'].item():.4f}"
            progress.set_postfix(**postfix)

    eval_policy = ema.shadow if ema is not None else policy
    eval_policy.eval()
    val_mse = 0.0
    total = 0
    with torch.no_grad():
        for obs, actions, _ in val_loader:
            obs = obs.to(device)
            actions = actions.to(device)
            pred = eval_policy.sample_action_chunk(obs)
            val_mse += torch.nn.functional.mse_loss(pred, actions, reduction="sum").item()
            total += actions.numel()

    val_mse /= max(total, 1)
    save_policy_checkpoint(args.output, policy, ema=ema, extra={"val_mse": val_mse})
    print(f"saved checkpoint to {args.output}")
    print(f"validation action MSE (NFE={config.num_inference_steps}): {val_mse:.6f}")


if __name__ == "__main__":
    main()
