"""Interactive Franka Panda Push-Block MuJoCo viewer (manual teleop or policy playback)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import mujoco.viewer
except ImportError as exc:  # pragma: no cover
    raise SystemExit("MuJoCo viewer is required: pip install -e '.[mujoco]'") from exc

from imeanflow_robotics.checkpoint import load_policy_checkpoint
from imeanflow_robotics.franka_env import WORKSPACE_HIGH, WORKSPACE_LOW, FrankaPushBlockEnv
from imeanflow_robotics.metrics import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Franka Panda Push-Block interactive viewer.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional policy checkpoint for autonomous rollout.")
    parser.add_argument("--nfe", type=int, default=2, help="Inference steps when running a checkpoint.")
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--no-obstacle", action="store_true")
    parser.add_argument("--step-size", type=float, default=0.020)
    parser.add_argument("--headless-steps", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def print_help(has_policy: bool) -> None:
    print()
    print("Franka Panda Push-Block Viewer (7-DoF Menagerie Panda + 6-DoF Damped IK)")
    if has_policy:
        print("  Mode: Autonomous Policy Rollout")
        print("  Space: pause / resume policy")
        print("  N: push a random lateral perturbation to the block")
    else:
        print("  Mode: Manual Keyboard Teleoperation")
        print("  W/S: move fingertip target +Y / -Y")
        print("  A/D: move fingertip target -X / +X")
        print("  Q/E: move fingertip target +Z / -Z")
    print("  R: reset scene with a new random task")
    print("  P: print fingertip, block, target, and error")
    print("  Esc or close the viewer window to exit")
    print()


def main() -> None:
    args = parse_args()
    policy = None
    with_obstacle = not args.no_obstacle
    if args.checkpoint is not None:
        device = resolve_device(args.device, require_jvp=False)
        policy, meta = load_policy_checkpoint(args.checkpoint, device=device, use_ema=True)
        policy.reset()
        if not args.no_obstacle and "with_obstacle" in meta:
            with_obstacle = bool(meta["with_obstacle"])

    env = FrankaPushBlockEnv(with_obstacle=with_obstacle)
    episode_seed = args.seed
    obs = env.reset(seed=episode_seed)

    tip_target = env.get_tip_xyz()

    if args.headless_steps > 0:
        for _ in range(args.headless_steps):
            if policy is not None:
                obs_t = torch.from_numpy(obs).to(device=policy.device, dtype=torch.float32)
                action = policy.select_action(obs_t, num_steps=args.nfe).squeeze(0).cpu().numpy()
            else:
                action = tip_target
            obs, info = env.step(action)
        print(f"tip_xyz={np.round(env.get_tip_xyz(), 4)}")
        print(f"block_xy={np.round(env.get_block_xy(), 4)}")
        print(f"target_xy={np.round(env.target_xy, 4)}")
        print(f"block_error_cm={100.0 * env.block_error():.2f}")
        print(f"ik_error={info['ik_error']:.4f}")
        env.close()
        return

    paused = False
    print_help(policy is not None)

    def key_callback(keycode: int) -> None:
        nonlocal tip_target, episode_seed, obs, paused
        if keycode == 32 and policy is not None:
            paused = not paused
            print(f"policy paused={paused}")
            return
        key = chr(keycode).lower() if 0 <= keycode < 256 else ""
        if policy is None:
            if key == "w":
                tip_target[1] += args.step_size
            elif key == "s":
                tip_target[1] -= args.step_size
            elif key == "a":
                tip_target[0] -= args.step_size
            elif key == "d":
                tip_target[0] += args.step_size
            elif key == "q":
                tip_target[2] += args.step_size
            elif key == "e":
                tip_target[2] -= args.step_size
            tip_target = np.clip(tip_target, WORKSPACE_LOW, WORKSPACE_HIGH)
        else:
            if key == "n":
                env.apply_block_perturbation(np.array([0.02, 0.05]))
                obs = env.get_obs()
                print("applied mid-episode block perturbation!")

        if key == "r":
            episode_seed += 1
            obs = env.reset(seed=episode_seed)
            tip_target = env.get_tip_xyz()
            if policy is not None:
                policy.reset()
            print(f"reset to seed={episode_seed}")
        elif key == "p":
            print(
                f"tip={np.round(env.get_tip_xyz(), 4)} | block={np.round(env.get_block_xy(), 4)} "
                f"| target={np.round(env.target_xy, 4)} | err={100.0 * env.block_error():.2f} cm"
            )

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            if policy is not None:
                if not paused:
                    obs_t = torch.from_numpy(obs).to(device=policy.device, dtype=torch.float32)
                    action = policy.select_action(obs_t, num_steps=args.nfe).squeeze(0).cpu().numpy()
                    obs, _ = env.step(action)
            else:
                obs, _ = env.step(tip_target)
            viewer.sync()
            time.sleep(env.model.opt.timestep * env.substeps)

    env.close()


if __name__ == "__main__":
    main()
