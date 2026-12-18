"""Closed-loop 3-way Franka Push-Block benchmark (BC vs. Flow Matching vs. iMeanFlow).

Evaluates deterministic BC (1-NFE) alongside generative Flow Matching and
iMeanFlow policies across NFE in {1, 2, 4, 8, 16} on identical held-out task
seeds, reporting:
  - task success rate (%)
  - obstacle collision rate (%)
  - multimodal left / right path balance (%)
  - mean final block-to-target error (cm)
  - single-chunk wall-clock latency (ms) & smoothness (Accel^2)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import load_policy_checkpoint
from imeanflow_robotics.franka_env import FrankaPushBlockEnv, classify_path_side
from imeanflow_robotics.metrics import (
    compute_action_smoothness,
    measure_inference_latency,
    resolve_device,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Franka Push-Block policies across NFE.")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="List of label=path pairs (e.g. BC=checkpoints/franka_bc.pt iMeanFlow=checkpoints/franka_imeanflow_th.pt).",
    )
    parser.add_argument("--nfe-list", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=180)
    parser.add_argument("--no-obstacle", action="store_true")
    parser.add_argument("--perturb-step", type=int, default=-1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=Path, default=Path("results/franka_benchmark.json"))
    parser.add_argument("--output-fig", type=Path, default=Path("assets/franka_nfe_pareto.png"))
    return parser.parse_args()


def rollout_policy_episode(
    env: FrankaPushBlockEnv,
    policy,
    *,
    seed: int,
    nfe: int,
    max_steps: int,
    perturb_step: int = -1,
) -> dict[str, Any]:
    obs = env.reset(seed=seed)
    policy.reset()
    torch.manual_seed(seed + 999)

    actions: list[np.ndarray] = []
    block_hist: list[np.ndarray] = []
    hit_obstacle = False
    device = policy.device

    for step in range(max_steps):
        if perturb_step >= 0 and step == perturb_step:
            rng = np.random.default_rng(seed + 77)
            delta = rng.choice([-1.0, 1.0], size=2) * np.array([0.025, 0.045])
            env.apply_block_perturbation(delta)
            obs = env.get_obs()

        obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32)
        act_t = policy.select_action(obs_t, num_steps=nfe)
        action = act_t.squeeze(0).detach().cpu().numpy()
        actions.append(action)
        obs, info = env.step(action)
        block_hist.append(info["block_xy"])
        hit_obstacle = hit_obstacle or bool(info["hit_obstacle"])
        if info["success"] and step >= 25:
            break

    smooth = compute_action_smoothness(np.asarray(actions, dtype=np.float32))
    side = (
        classify_path_side(np.asarray(block_hist, dtype=np.float32), env.obstacle_xy)
        if env.with_obstacle
        else 0
    )
    return {
        "seed": seed,
        "success": env.is_success(),
        "hit_obstacle": hit_obstacle,
        "mode_side": side,
        "final_error_cm": 100.0 * env.block_error(),
        "steps": len(actions),
        "smoothness_accel_sq": smooth.mean_accel_sq,
    }


def plot_benchmark(results: dict[str, list[dict[str, Any]]], output_path: Path) -> None:
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706"]
    markers = ["o", "s", "^", "D", "v"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=160)

    color_idx = 0
    for label, rows in results.items():
        if not rows:
            continue
        is_bc = rows[0].get("algo") == "bc"
        if is_bc:
            r = rows[0]
            axes[0].scatter(
                [r["latency_ms"]],
                [r["success_rate"]],
                color="#475569",
                marker="X",
                s=130,
                zorder=6,
                label=f"{label} (1-NFE det.)",
            )
            axes[1].axhline(
                r["success_rate"],
                color="#475569",
                linestyle="--",
                linewidth=2.0,
                label=f"{label} ({r['success_rate']:.0f}%)",
            )
            axes[2].axhline(
                r["collision_rate"],
                color="#475569",
                linestyle="--",
                linewidth=2.0,
                label=f"{label} ({r['collision_rate']:.0f}%)",
            )
            continue

        color = colors[color_idx % len(colors)]
        marker = markers[color_idx % len(markers)]
        color_idx += 1

        nfes = [r["nfe"] for r in rows]
        succ = [r["success_rate"] for r in rows]
        colls = [r["collision_rate"] for r in rows]
        lats = [r["latency_ms"] for r in rows]

        axes[0].plot(lats, succ, color=color, marker=marker, linewidth=2.3, markersize=7, label=label)
        for lat, s, nfe in zip(lats, succ, nfes, strict=True):
            axes[0].annotate(
                f"NFE={nfe}", (lat, s), textcoords="offset points", xytext=(5, 4), fontsize=8, color=color
            )
        axes[1].plot(nfes, succ, color=color, marker=marker, linewidth=2.3, markersize=7, label=label)
        axes[2].plot(nfes, colls, color=color, marker=marker, linewidth=2.3, markersize=7, label=label)

    axes[0].set_title("Pareto Frontier: Latency vs. Success Rate")
    axes[0].set_xlabel("Inference Latency per Chunk (ms)")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Task Success Rate vs. NFE")
    axes[1].set_xlabel("Function Evaluations (NFE)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_ylim(-5, 108)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8.5)

    axes[2].set_title("Obstacle Collision Rate vs. NFE (Lower is Better)")
    axes[2].set_xlabel("Function Evaluations (NFE)")
    axes[2].set_ylabel("Obstacle Collision Rate (%)")
    axes[2].set_xscale("log", base=2)
    axes[2].set_ylim(-5, 108)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Franka Panda Multimodal Obstacle Push: BC vs. Flow Matching vs. iMeanFlow",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device, require_jvp=False)

    # Auto-detect obstacle mode from first checkpoint metadata unless overridden.
    first_path = Path(args.checkpoints[0].split("=", 1)[-1])
    _, first_meta = load_policy_checkpoint(first_path, device="cpu", use_ema=True)
    with_obstacle = (not args.no_obstacle) and bool(first_meta.get("with_obstacle", True))
    env = FrankaPushBlockEnv(with_obstacle=with_obstacle)

    all_results: dict[str, list[dict[str, Any]]] = {}
    md_lines = [
        "| Method | NFE | Success (%) | Obstacle Coll. (%) | Left/Right (%) | Final Err (cm) | Latency (ms) | Smoothness |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for spec in args.checkpoints:
        label, path_str = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        policy, _ = load_policy_checkpoint(Path(path_str), device=device, use_ema=True)
        dummy_obs = torch.zeros(1, policy.config.n_obs_steps, policy.config.obs_dim, device=device)
        if policy.config.n_obs_steps == 1:
            dummy_obs = dummy_obs.squeeze(1)

        eval_nfes = [1] if policy.algo_name == "bc" else args.nfe_list
        method_rows: list[dict[str, Any]] = []
        print(f"\n=== Evaluating {label} ({policy.algo_name}, obstacle={with_obstacle}, device={device}) ===")
        for nfe in eval_nfes:
            lat = measure_inference_latency(policy, dummy_obs, num_steps=nfe, warmup=5, repeats=30)
            episodes = [
                rollout_policy_episode(
                    env,
                    policy,
                    seed=args.start_seed + i,
                    nfe=nfe,
                    max_steps=args.max_steps,
                    perturb_step=args.perturb_step,
                )
                for i in range(args.num_seeds)
            ]
            success_rate = 100.0 * float(np.mean([e["success"] for e in episodes]))
            collision_rate = 100.0 * float(np.mean([e["hit_obstacle"] for e in episodes]))
            left_pct = 100.0 * float(np.mean([e["mode_side"] == 1 for e in episodes]))
            right_pct = 100.0 * float(np.mean([e["mode_side"] == -1 for e in episodes]))
            mean_error_cm = float(np.mean([e["final_error_cm"] for e in episodes]))
            mean_smooth = float(np.mean([e["smoothness_accel_sq"] for e in episodes]))

            row = {
                "method": label,
                "algo": policy.algo_name,
                "nfe": int(nfe),
                "num_seeds": args.num_seeds,
                "success_rate": round(success_rate, 2),
                "collision_rate": round(collision_rate, 2),
                "left_pct": round(left_pct, 1),
                "right_pct": round(right_pct, 1),
                "mean_error_cm": round(mean_error_cm, 3),
                "latency_ms": round(lat.mean_ms, 3),
                "chunk_hz": round(lat.chunk_hz, 1),
                "smoothness_accel_sq": round(mean_smooth, 6),
            }
            method_rows.append(row)
            print(
                f"NFE={nfe:>2} | succ={success_rate:>5.1f}% | coll={collision_rate:>5.1f}% "
                f"| L/R={left_pct:>4.0f}/{right_pct:<4.0f}% | err={mean_error_cm:>5.2f} cm "
                f"| lat={lat.mean_ms:>5.2f} ms"
            )
            md_lines.append(
                f"| {label} | {nfe} | {success_rate:.1f}% | {collision_rate:.1f}% | "
                f"{left_pct:.0f}/{right_pct:.0f}% | {mean_error_cm:.2f} | {lat.mean_ms:.2f} | {mean_smooth:.5f} |"
            )

        all_results[label] = method_rows

    env.close()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md_path = args.output_json.with_suffix(".md")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    plot_benchmark(all_results, args.output_fig)

    print(f"\nSaved JSON benchmark to {args.output_json}")
    print(f"Saved Markdown table to {md_path}")
    print(f"Saved Pareto figure to {args.output_fig}")


if __name__ == "__main__":
    main()
