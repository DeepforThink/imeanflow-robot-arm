"""7-DoF Franka Panda Precision Block Stacking IL training & multi-NFE evaluation."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import (
    build_policy,
    load_policy_checkpoint,
    save_policy_checkpoint,
)
from imeanflow_robotics.config import IMeanFlowConfig
from imeanflow_robotics.ema import EMAModel
from imeanflow_robotics.franka_dataset import FrankaSequenceDataset
from imeanflow_robotics.franka_stack_env import FrankaStackEnv, rollout_franka_stack_expert
from imeanflow_robotics.metrics import measure_inference_latency, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Franka Precision Block Stacking IL pipeline.")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--train-steps", type=int, default=2500)
    parser.add_argument("--eval-seeds", type=int, default=30)
    parser.add_argument("--nfe-list", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data", type=Path, default=Path("data/franka_stack.npz"))
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def collect_stack_demos(out_path: Path, episodes: int) -> None:
    env = FrankaStackEnv()
    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    episode_ends: list[int] = []
    errors: list[float] = []
    total = 0
    seed = 0

    pbar = tqdm(total=episodes, desc="collecting stack demos")
    while len(episode_ends) < episodes and seed < episodes * 2:
        tr = rollout_franka_stack_expert(env, seed=seed, max_steps=125)
        seed += 1
        if not tr.stacked:
            continue
        obs_chunks.append(tr.obs)
        act_chunks.append(tr.actions)
        total += len(tr.obs)
        episode_ends.append(total)
        errors.append(tr.final_xy_error)
        pbar.update(1)
    pbar.close()
    env.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=np.concatenate(obs_chunks, axis=0).astype(np.float32),
        actions=np.concatenate(act_chunks, axis=0).astype(np.float32),
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
        final_errors=np.asarray(errors, dtype=np.float32),
    )
    print(
        f"saved {len(episode_ends)} stack demos ({total} steps, mean err {1000*np.mean(errors):.1f} mm) to {out_path}"
    )


def train_stack_policy(data_path: Path, algo: str, steps: int, device: str, out_path: Path) -> None:
    torch.manual_seed(42)
    dataset = FrankaSequenceDataset(data_path, horizon=16, n_obs_steps=2)
    n_train = int(0.92 * len(dataset))
    train_set, _ = random_split(
        dataset, [n_train, len(dataset) - n_train], generator=torch.Generator().manual_seed(42)
    )
    loader = DataLoader(train_set, batch_size=128, shuffle=True, drop_last=True)

    cfg = IMeanFlowConfig(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        horizon=16,
        n_action_steps=6,
        n_obs_steps=2,
        hidden_dim=160,
        num_layers=4,
        num_heads=4,
        t_conditioning="th",
        norm_p=0.5,
        use_ema=True,
        ema_decay=0.995,
        num_inference_steps=1 if algo == "bc" else 2,
    )
    policy = build_policy(algo, cfg).to(device)
    policy.fit_normalizer(dataset.all_obs, dataset.all_actions)
    ema = EMAModel(policy, decay=cfg.ema_decay)

    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    it = iter(loader)
    t0 = time.perf_counter()
    for _ in tqdm(range(steps), desc=f"stack {algo} ({device})"):
        try:
            obs, act, pad = next(it)
        except StopIteration:
            it = iter(loader)
            obs, act, pad = next(it)
        obs, act, pad = obs.to(device), act.to(device), pad.to(device)
        policy.train()
        loss, _ = policy.compute_loss(obs, act, pad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        sched.step()
        ema.update(policy)

    save_policy_checkpoint(out_path, policy, ema=ema, extra={"task": "precision_stack", "steps": steps})
    print(f"saved {out_path} ({time.perf_counter() - t0:.1f}s)")


def rollout_stack_policy(
    env: FrankaStackEnv,
    policy,
    *,
    seed: int,
    nfe: int,
    max_steps: int = 125,
    render: bool = False,
) -> dict[str, Any]:
    obs = env.reset(seed=seed)
    policy.reset()
    torch.manual_seed(seed + 999)
    frames: list[np.ndarray] = []
    device = policy.device

    for step in range(max_steps):
        if render:
            frames.append(env.render(camera="demo"))
        obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32)
        act = policy.select_action(obs_t, num_steps=nfe).squeeze(0).cpu().numpy()
        obs, info = env.step(act)
        if info["stacked"] and step >= 45:
            if render:
                for _ in range(8):
                    frames.append(env.render(camera="demo"))
            break

    return {
        "seed": seed,
        "lifted": env.was_lifted(),
        "stacked": env.is_stacked(),
        "final_error_mm": 1000.0 * env.stack_xy_error(),
        "frames": frames,
    }


def main() -> None:
    args = parse_args()
    train_dev = resolve_device(args.device, require_jvp=False)

    if not args.skip_collect:
        collect_stack_demos(args.data, args.episodes)

    bc_ckpt = Path("checkpoints/franka_stack_bc.pt")
    fm_ckpt = Path("checkpoints/franka_stack_flow_matching.pt")
    imf_ckpt = Path("checkpoints/franka_stack_imeanflow.pt")
    if not args.skip_train:
        train_stack_policy(args.data, "bc", args.train_steps, train_dev, bc_ckpt)
        train_stack_policy(args.data, "flow_matching", args.train_steps, train_dev, fm_ckpt)
        train_stack_policy(args.data, "imeanflow", args.train_steps, train_dev, imf_ckpt)

    env = FrankaStackEnv()
    for label, ckpt in (
        ("BC (MSE)", bc_ckpt),
        ("Flow Matching", fm_ckpt),
        ("iMeanFlow (IL)", imf_ckpt),
    ):
        policy, _ = load_policy_checkpoint(ckpt, device="cpu", use_ema=True)
        dummy = torch.zeros(1, policy.config.n_obs_steps, policy.config.obs_dim)
        eval_nfes = [1] if policy.algo_name == "bc" else args.nfe_list
        print(f"\n=== Franka Precision Stack: {label} ===")
        for nfe in eval_nfes:
            lat = measure_inference_latency(policy, dummy, num_steps=nfe, warmup=5, repeats=30)
            eps = [
                rollout_stack_policy(env, policy, seed=40000 + i, nfe=nfe)
                for i in range(args.eval_seeds)
            ]
            lift_r = 100.0 * float(np.mean([e["lifted"] for e in eps]))
            stk_r = 100.0 * float(np.mean([e["stacked"] for e in eps]))
            err_mm = float(np.mean([e["final_error_mm"] for e in eps]))
            print(
                f"NFE={nfe:>2} | lift={lift_r:>5.1f}% | stack_succ={stk_r:>5.1f}% "
                f"| err={err_mm:>5.1f} mm | lat={lat.mean_ms:.2f} ms"
            )
    env.close()


if __name__ == "__main__":
    main()
