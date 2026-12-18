"""Batch-collect balanced multimodal Franka Panda Push-Block demonstrations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.franka_env import FrankaPushBlockEnv, rollout_franka_expert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect balanced 50/50 multimodal Franka Panda Push-Block demonstrations."
    )
    parser.add_argument(
        "--episodes", type=int, default=160, help="Target number of clean successful episodes."
    )
    parser.add_argument("--max-attempts", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=170)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument(
        "--no-obstacle",
        action="store_true",
        help="Disable the central obstacle pillar (open-table unimodal push).",
    )
    parser.add_argument("--output", type=Path, default=Path("data/franka_obstacle_push.npz"))
    parser.add_argument(
        "--save-preview", type=Path, default=None, help="Optional GIF path for first episode."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with_obstacle = not args.no_obstacle
    env = FrankaPushBlockEnv(with_obstacle=with_obstacle)

    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    episode_ends: list[int] = []
    episode_seeds: list[int] = []
    episode_sides: list[int] = []
    errors: list[float] = []

    total_steps = 0
    saved_preview = False
    attempts = 0
    seed = args.start_seed
    left_count = 0
    right_count = 0

    pbar = tqdm(total=args.episodes, desc="collecting franka demos")
    while len(episode_ends) < args.episodes and attempts < args.max_attempts:
        # Enforce strict 50/50 Left (+1) / Right (-1) balance in obstacle mode.
        target_side = 1 if left_count <= right_count else -1
        render_this = args.save_preview is not None and not saved_preview
        trace = rollout_franka_expert(
            env,
            seed=seed,
            side=target_side,
            max_steps=args.max_steps,
            render=render_this,
        )
        attempts += 1
        seed += 1
        if not trace.success or (with_obstacle and trace.hit_obstacle):
            continue
        if with_obstacle and trace.mode_side != target_side:
            continue

        obs_chunks.append(trace.obs)
        act_chunks.append(trace.actions)
        total_steps += len(trace.obs)
        episode_ends.append(total_steps)
        episode_seeds.append(seed - 1)
        episode_sides.append(trace.mode_side)
        errors.append(trace.final_error)
        if target_side == 1:
            left_count += 1
        else:
            right_count += 1
        pbar.update(1)

        if render_this and trace.frames:
            args.save_preview.parent.mkdir(parents=True, exist_ok=True)
            imgs = [Image.fromarray(f) for f in trace.frames]
            imgs[0].save(
                args.save_preview,
                save_all=True,
                append_images=imgs[1:],
                duration=60,
                loop=0,
            )
            saved_preview = True

    pbar.close()
    env.close()

    if not obs_chunks:
        raise SystemExit("No successful episodes collected; inspect expert parameters.")

    obs_all = np.concatenate(obs_chunks, axis=0).astype(np.float32)
    act_all = np.concatenate(act_chunks, axis=0).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        obs=obs_all,
        actions=act_all,
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
        episode_seeds=np.asarray(episode_seeds, dtype=np.int64),
        episode_sides=np.asarray(episode_sides, dtype=np.int64),
        final_errors=np.asarray(errors, dtype=np.float32),
        with_obstacle=np.asarray(with_obstacle, dtype=np.bool_),
    )

    expert_rate = 100.0 * len(episode_ends) / max(attempts, 1)
    print(f"saved {len(episode_ends)} episodes ({total_steps} transitions) to {args.output}")
    print(f"task mode: {'multimodal obstacle avoidance' if with_obstacle else 'open table'}")
    if with_obstacle:
        print(f"mode split: left={left_count}, right={right_count} (0 obstacle collisions)")
    print(f"clean expert yield: {expert_rate:.1f}% ({len(episode_ends)}/{attempts})")
    print(f"mean final block error: {100.0 * float(np.mean(errors)):.2f} cm")
    if saved_preview:
        print(f"saved expert preview GIF to {args.save_preview}")


if __name__ == "__main__":
    main()
