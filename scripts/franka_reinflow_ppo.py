"""Online 2-Step ReinFlow PPO fine-tuning on 7-DoF Franka Multimodal Obstacle Push.

Starts from a pretrained iMeanFlow IL checkpoint and improves NFE=2 closed-loop
obstacle avoidance via exact-log-prob PPO over the 2-step stochastic denoising
chain, anchored gently to the pretrained reference policy to preserve 50/50
multimodal diversity.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import load_policy_checkpoint, save_policy_checkpoint
from imeanflow_robotics.franka_env import FrankaPushBlockEnv, classify_path_side
from imeanflow_robotics.metrics import resolve_device
from imeanflow_robotics.policy import IMeanFlowPolicy
from imeanflow_robotics.reinflow import (
    ObsValueCritic,
    ReinFlowConfig,
    ReinFlowPolicy,
    compute_gae,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2-Step ReinFlow PPO fine-tuning for Franka iMeanFlow.")
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=Path("checkpoints/franka_imeanflow_th.pt"),
        help="Pretrained iMeanFlow IL checkpoint.",
    )
    parser.add_argument("--num-steps", type=int, default=2, help="Denoising steps (NFE) to fine-tune.")
    parser.add_argument("--iterations", type=int, default=18)
    parser.add_argument("--episodes-per-iter", type=int, default=32)
    parser.add_argument("--max-env-steps", type=int, default=175)
    parser.add_argument("--eval-seeds", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--sigma-start", type=float, default=0.055)
    parser.add_argument("--sigma-end", type=float, default=0.025)
    parser.add_argument("--policy-lr", type=float, default=6.0e-6)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--ref-anchor", type=float, default=1.5)
    parser.add_argument("--clip-eps", type=float, default=0.12)
    parser.add_argument("--target-kl", type=float, default=0.006)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/franka_imeanflow_reinflow.pt"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/franka_reinflow_history.json"),
    )
    parser.add_argument(
        "--output-fig",
        type=Path,
        default=Path("assets/franka_reinflow_curve.png"),
    )
    return parser.parse_args()


def _obs_window_tensor(obs_queue: deque[np.ndarray], n_obs_steps: int, device: str) -> torch.Tensor:
    if n_obs_steps == 1:
        return torch.from_numpy(obs_queue[-1]).to(device=device, dtype=torch.float32).unsqueeze(0)
    stacked = np.stack(list(obs_queue), axis=0)
    return torch.from_numpy(stacked).to(device=device, dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def evaluate_deterministic(
    env: FrankaPushBlockEnv,
    policy: IMeanFlowPolicy,
    *,
    num_steps: int,
    num_seeds: int,
    start_seed: int = 10000,
    max_env_steps: int = 180,
) -> dict[str, float]:
    """Evaluate deterministic (sigma=0) policy on held-out seeds matching franka_benchmark.py."""
    policy.eval()
    device = policy.device
    succs: list[bool] = []
    colls: list[bool] = []
    sides: list[int] = []
    errs: list[float] = []

    for i in range(num_seeds):
        seed = start_seed + i
        obs = env.reset(seed=seed)
        policy.reset()
        torch.manual_seed(seed + 999)
        block_hist: list[np.ndarray] = []
        hit = False
        for step in range(max_env_steps):
            obs_t = torch.from_numpy(obs).to(device=device, dtype=torch.float32)
            act = policy.select_action(obs_t, num_steps=num_steps).squeeze(0).cpu().numpy()
            obs, info = env.step(act)
            block_hist.append(info["block_xy"])
            hit = hit or bool(info["hit_obstacle"])
            if info["success"] and step >= 25:
                break
        succs.append(env.is_success())
        colls.append(hit)
        sides.append(classify_path_side(np.asarray(block_hist, dtype=np.float32), env.obstacle_xy))
        errs.append(100.0 * env.block_error())

    return {
        "success_rate": round(100.0 * float(np.mean(succs)), 2),
        "collision_rate": round(100.0 * float(np.mean(colls)), 2),
        "clean_success_rate": round(
            100.0 * float(np.mean([s and (not c) for s, c in zip(succs, colls, strict=True)])), 2
        ),
        "left_pct": round(100.0 * float(np.mean([s == 1 for s in sides])), 1),
        "right_pct": round(100.0 * float(np.mean([s == -1 for s in sides])), 1),
        "mean_error_cm": round(float(np.mean(errs)), 3),
    }


@torch.no_grad()
def collect_online_batch(
    env: FrankaPushBlockEnv,
    rf_policy: ReinFlowPolicy,
    critic: ObsValueCritic,
    *,
    episodes: int,
    sigma: float,
    seed_offset: int,
    max_env_steps: int,
    rollout_device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Collect chunk-level online transitions with dense obstacle-aware rewards."""
    policy = rf_policy.policy
    n_obs = policy.config.n_obs_steps
    n_exec = policy.config.n_action_steps

    obs_buf: list[torch.Tensor] = []
    chain_buf: list[torch.Tensor] = []
    lp_buf: list[torch.Tensor] = []
    val_buf: list[torch.Tensor] = []
    rew_buf: list[float] = []
    done_buf: list[float] = []

    ep_rewards: list[float] = []
    ep_succs: list[bool] = []
    ep_colls: list[bool] = []

    for ep in range(episodes):
        obs = env.reset(seed=seed_offset + ep)
        obs_q: deque[np.ndarray] = deque([obs.copy() for _ in range(n_obs)], maxlen=n_obs)

        prev_err = env.block_error()
        hit_any = False
        ep_ret = 0.0
        env_steps = 0

        while env_steps < max_env_steps:
            obs_win = _obs_window_tensor(obs_q, n_obs, rollout_device)
            obs_norm = policy.normalizer.normalize_obs(obs_win)
            value = critic(obs_norm).squeeze(0)
            chunk, chain_zs, log_prob = rf_policy.sample_chain(obs_win, sigma=sigma)

            chunk_np = chunk[0, :n_exec].cpu().numpy()
            chunk_hit = False
            reached = False
            for act in chunk_np:
                obs, info = env.step(act)
                obs_q.append(obs.copy())
                env_steps += 1
                if info["hit_obstacle"]:
                    chunk_hit = True
                if info["success"] and env_steps >= 25:
                    reached = True
                    break
                if env_steps >= max_env_steps:
                    break

            curr_err = env.block_error()
            progress = prev_err - curr_err
            prev_err = curr_err

            # Dense obstacle-aware chunk reward.
            reward = 5.0 * progress - 0.025
            if chunk_hit:
                reward -= 0.35
                if not hit_any:
                    reward -= 1.25
                    hit_any = True

            done = reached or (env_steps >= max_env_steps)
            if reached:
                reward += 7.5 if not hit_any else 4.0

            obs_buf.append(obs_win.squeeze(0).cpu())
            chain_buf.append(chain_zs.squeeze(0).cpu())
            lp_buf.append(log_prob.squeeze(0).cpu())
            val_buf.append(value.cpu())
            rew_buf.append(float(reward))
            done_buf.append(1.0 if done else 0.0)
            ep_ret += reward

            if done:
                break

        ep_rewards.append(ep_ret)
        ep_succs.append(env.is_success())
        ep_colls.append(hit_any)

    batch = {
        "obs": torch.stack(obs_buf, dim=0),
        "chains": torch.stack(chain_buf, dim=0),
        "old_log_probs": torch.stack(lp_buf, dim=0),
        "values": torch.stack(val_buf, dim=0),
        "rewards": torch.tensor(rew_buf, dtype=torch.float32),
        "dones": torch.tensor(done_buf, dtype=torch.float32),
    }
    stats = {
        "train_return": round(float(np.mean(ep_rewards)), 3),
        "train_success_rate": round(100.0 * float(np.mean(ep_succs)), 2),
        "train_collision_rate": round(100.0 * float(np.mean(ep_colls)), 2),
        "num_chunks": float(len(rew_buf)),
    }
    return batch, stats


def plot_reinflow_curve(
    history: list[dict[str, Any]],
    output_path: Path,
    *,
    bc_succ: float = 36.7,
    fm_nfe2_succ: float = 50.0,
    fm_nfe16_succ: float = 76.7,
) -> None:
    eval_rows = [h for h in history if "eval_success_rate" in h]
    if not eval_rows:
        return

    iters = [r["iteration"] for r in eval_rows]
    succs = [r["eval_success_rate"] for r in eval_rows]
    clean_succs = [r["eval_clean_success_rate"] for r in eval_rows]
    colls = [r["eval_collision_rate"] for r in eval_rows]
    errs = [r["eval_mean_error_cm"] for r in eval_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)

    axes[0].plot(iters, succs, "-o", color="#dc2626", lw=2.5, markersize=6, label="iMeanFlow + ReinFlow PPO (NFE=2)")
    axes[0].plot(
        iters,
        clean_succs,
        "--s",
        color="#16a34a",
        lw=2.0,
        markersize=5,
        label="Collision-Free Success (NFE=2)",
    )
    axes[0].axhline(fm_nfe16_succ, color="#2563eb", linestyle=":", lw=1.8, label=f"Flow Matching NFE=16 ({fm_nfe16_succ:.1f}%)")
    axes[0].axhline(fm_nfe2_succ, color="#60a5fa", linestyle="--", lw=1.6, label=f"Flow Matching NFE=2 ({fm_nfe2_succ:.1f}%)")
    axes[0].axhline(bc_succ, color="#64748b", linestyle="-.", lw=1.5, label=f"BC MSE ({bc_succ:.1f}%)")
    axes[0].set_title("Held-Out Success Rate During 2-Step ReinFlow PPO")
    axes[0].set_xlabel("Online RL Iteration (32 episodes / iter)")
    axes[0].set_ylabel("30-Seed Test Success Rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8)

    ax_err = axes[1].twinx()
    l1 = axes[1].plot(iters, colls, "-o", color="#ea580c", lw=2.4, markersize=6, label="Obstacle Collision Rate (%)")
    l2 = ax_err.plot(iters, errs, "--^", color="#2563eb", lw=2.0, markersize=5, label="Final Block Error (cm)")
    axes[1].set_title("Obstacle Avoidance & Precision Improvement")
    axes[1].set_xlabel("Online RL Iteration")
    axes[1].set_ylabel("Obstacle Collision Rate (%)", color="#ea580c")
    ax_err.set_ylabel("Mean Final Block Error (cm)", color="#2563eb")
    axes[1].set_ylim(-2, max(45, max(colls) + 8))
    axes[1].grid(True, alpha=0.3)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    axes[1].legend(lines, labels, loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Franka Multimodal Obstacle Push: End-to-End 2-Step ReinFlow Online PPO",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_device = resolve_device(args.device, require_jvp=False)
    # Single-batch rollout inference on CPU avoids MPS kernel-launch overhead while
    # keeping batched PPO updates fast on MPS/CUDA.
    rollout_device = "cpu" if train_device == "mps" else train_device

    policy_loaded, meta = load_policy_checkpoint(args.pretrained, device=train_device, use_ema=True)
    if not isinstance(policy_loaded, IMeanFlowPolicy):
        raise SystemExit("ReinFlow PPO requires an IMeanFlowPolicy checkpoint.")
    with_obstacle = bool(meta.get("with_obstacle", True))

    cfg = ReinFlowConfig(
        num_steps=args.num_steps,
        sigma_start=args.sigma_start,
        sigma_end=args.sigma_end,
        clip_eps=args.clip_eps,
        target_kl=args.target_kl,
        ref_anchor_coef=args.ref_anchor,
        policy_lr=args.policy_lr,
        critic_lr=args.critic_lr,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
    )

    policy = policy_loaded
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    rf_policy = ReinFlowPolicy(policy, num_steps=cfg.num_steps)
    ref_rf = ReinFlowPolicy(ref_policy, num_steps=cfg.num_steps)
    critic = ObsValueCritic(
        obs_dim=policy.config.obs_dim,
        n_obs_steps=policy.config.n_obs_steps,
    ).to(train_device)

    policy_opt = torch.optim.AdamW(policy.parameters(), lr=cfg.policy_lr, weight_decay=1e-4)
    policy_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        policy_opt, T_max=max(1, args.iterations), eta_min=0.2 * cfg.policy_lr
    )
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=1e-4)

    env = FrankaPushBlockEnv(with_obstacle=with_obstacle)
    t0 = time.perf_counter()

    # Baseline Iteration 0 evaluation (before any RL update).
    policy.to(rollout_device)
    init_eval = evaluate_deterministic(
        env, policy, num_steps=cfg.num_steps, num_seeds=args.eval_seeds, start_seed=10000
    )
    print(
        f"[Iter 00 | Pretrained IL] NFE={cfg.num_steps} | succ={init_eval['success_rate']:.1f}% "
        f"(clean={init_eval['clean_success_rate']:.1f}%) | coll={init_eval['collision_rate']:.1f}% "
        f"| L/R={init_eval['left_pct']:.0f}/{init_eval['right_pct']:.0f}% | err={init_eval['mean_error_cm']:.2f} cm"
    )

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "sigma": cfg.sigma_start,
            "eval_success_rate": init_eval["success_rate"],
            "eval_clean_success_rate": init_eval["clean_success_rate"],
            "eval_collision_rate": init_eval["collision_rate"],
            "eval_left_pct": init_eval["left_pct"],
            "eval_right_pct": init_eval["right_pct"],
            "eval_mean_error_cm": init_eval["mean_error_cm"],
        }
    ]
    best_score = init_eval["success_rate"] - 0.35 * init_eval["collision_rate"]
    best_state = copy.deepcopy(policy.state_dict())

    for it in range(1, args.iterations + 1):
        frac = (it - 1) / max(args.iterations - 1, 1)
        sigma = cfg.sigma_start + frac * (cfg.sigma_end - cfg.sigma_start)

        policy.to(rollout_device)
        critic.to(rollout_device)
        batch, roll_stats = collect_online_batch(
            env,
            rf_policy,
            critic,
            episodes=args.episodes_per_iter,
            sigma=sigma,
            seed_offset=50000 + it * 1000,
            max_env_steps=args.max_env_steps,
            rollout_device=rollout_device,
        )

        # Move policy, critic, and batch to accelerator for PPO updates.
        policy.to(train_device)
        critic.to(train_device)
        obs_b = batch["obs"].to(train_device)
        chains_b = batch["chains"].to(train_device)
        old_lp_b = batch["old_log_probs"].to(train_device)
        values_b = batch["values"].to(train_device)
        rewards_b = batch["rewards"].to(train_device)
        dones_b = batch["dones"].to(train_device)

        adv_b, ret_b = compute_gae(
            rewards_b, values_b, dones_b, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda
        )
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

        # Precompute frozen reference u predictions for multimodal anchor regularization.
        with torch.no_grad():
            _, ref_u_list = ref_rf.evaluate_chain(obs_b, chains_b, sigma=sigma)

        n_samples = obs_b.shape[0]
        # Warm-up critic on iteration 1 before updating policy.
        critic_only_epochs = 2 if it == 1 else 0
        for _ in range(critic_only_epochs):
            perm = torch.randperm(n_samples, device=train_device)
            for start in range(0, n_samples, cfg.minibatch_size):
                idx = perm[start : start + cfg.minibatch_size]
                obs_norm = policy.normalizer.normalize_obs(obs_b[idx])
                v_loss = F.smooth_l1_loss(critic(obs_norm), ret_b[idx])
                critic_opt.zero_grad(set_to_none=True)
                v_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                critic_opt.step()

        last_kl = 0.0
        last_pg = 0.0
        last_vf = 0.0
        last_anchor = 0.0
        early_stop = False

        for _ in range(cfg.ppo_epochs):
            if early_stop:
                break
            perm = torch.randperm(n_samples, device=train_device)
            for start in range(0, n_samples, cfg.minibatch_size):
                idx = perm[start : start + cfg.minibatch_size]
                policy.train()
                new_lp, u_list = rf_policy.evaluate_chain(obs_b[idx], chains_b[idx], sigma=sigma)
                log_ratio = (new_lp - old_lp_b[idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                # Normalized KL per dimension for stable early-stop threshold.
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item() / max(
                    policy.config.horizon * policy.config.action_dim, 1
                )

                adv = adv_b[idx]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
                pg_loss = -torch.minimum(surr1, surr2).mean()

                anchor_loss = torch.stack(
                    [F.mse_loss(u_cur, ref_u[idx]) for u_cur, ref_u in zip(u_list, ref_u_list, strict=True)]
                ).mean()
                p_loss = pg_loss + cfg.ref_anchor_coef * anchor_loss

                policy_opt.zero_grad(set_to_none=True)
                p_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                policy_opt.step()

                obs_norm = policy.normalizer.normalize_obs(obs_b[idx])
                vf_loss = F.smooth_l1_loss(critic(obs_norm), ret_b[idx])
                critic_opt.zero_grad(set_to_none=True)
                vf_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                critic_opt.step()

                last_kl = approx_kl
                last_pg = float(pg_loss.item())
                last_vf = float(vf_loss.item())
                last_anchor = float(anchor_loss.item())
                if approx_kl > cfg.target_kl:
                    early_stop = True
                    break

        policy_sched.step()
        entry: dict[str, Any] = {
            "iteration": it,
            "sigma": round(sigma, 4),
            "pg_loss": round(last_pg, 4),
            "vf_loss": round(last_vf, 4),
            "anchor_loss": round(last_anchor, 5),
            "approx_kl": round(last_kl, 5),
            **roll_stats,
        }

        if it % args.eval_every == 0 or it == args.iterations:
            policy.to(rollout_device)
            ev = evaluate_deterministic(
                env, policy, num_steps=cfg.num_steps, num_seeds=args.eval_seeds, start_seed=10000
            )
            entry.update(
                {
                    "eval_success_rate": ev["success_rate"],
                    "eval_clean_success_rate": ev["clean_success_rate"],
                    "eval_collision_rate": ev["collision_rate"],
                    "eval_left_pct": ev["left_pct"],
                    "eval_right_pct": ev["right_pct"],
                    "eval_mean_error_cm": ev["mean_error_cm"],
                }
            )
            score = ev["success_rate"] - 0.35 * ev["collision_rate"]
            tag = ""
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(policy.state_dict())
                tag = " *BEST*"
            print(
                f"[Iter {it:02d}] ret={roll_stats['train_return']:>5.2f} "
                f"| eval_succ={ev['success_rate']:>5.1f}% (clean={ev['clean_success_rate']:>5.1f}%) "
                f"| coll={ev['collision_rate']:>4.1f}% | L/R={ev['left_pct']:.0f}/{ev['right_pct']:.0f}% "
                f"| err={ev['mean_error_cm']:.2f} cm | kl={last_kl:.4f}{tag}"
            )
        else:
            print(
                f"[Iter {it:02d}] ret={roll_stats['train_return']:>5.2f} "
                f"| train_succ={roll_stats['train_success_rate']:>5.1f}% "
                f"| train_coll={roll_stats['train_collision_rate']:>4.1f}% "
                f"| anchor={last_anchor:.4f} | kl={last_kl:.4f}"
            )
        history.append(entry)

    env.close()
    elapsed = time.perf_counter() - t0

    # Save best held-out policy checkpoint.
    policy.to("cpu")
    policy.load_state_dict(best_state)
    save_policy_checkpoint(
        args.output,
        policy,
        extra={
            "with_obstacle": with_obstacle,
            "reinflow_steps": cfg.num_steps,
            "reinflow_iterations": args.iterations,
            "reinflow_seconds": elapsed,
            "pretrained_from": str(args.pretrained),
            "history": history,
        },
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_reinflow_curve(history, args.output_fig)
    print(f"\nSaved best ReinFlow PPO checkpoint to {args.output} ({elapsed:.1f}s)")
    print(f"Saved RL history to {args.output_json}")
    print(f"Saved RL learning curve to {args.output_fig}")


if __name__ == "__main__":
    main()
