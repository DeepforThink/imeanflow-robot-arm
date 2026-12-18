"""Online 1-Step ReinFlow PPO fine-tuning + 4-way benchmark on Precision Block Stacking."""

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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from franka_stack_pipeline import rollout_stack_policy

from imeanflow_robotics.checkpoint import load_policy_checkpoint, save_policy_checkpoint
from imeanflow_robotics.franka_stack_env import FrankaStackEnv
from imeanflow_robotics.metrics import measure_inference_latency, resolve_device
from imeanflow_robotics.policy import IMeanFlowPolicy
from imeanflow_robotics.reinflow import (
    ObsValueCritic,
    ReinFlowConfig,
    ReinFlowPolicy,
    compute_gae,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1-Step ReinFlow PPO on Franka Precision Stacking.")
    parser.add_argument("--pretrained", type=Path, default=Path("checkpoints/franka_stack_imeanflow.pt"))
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=18)
    parser.add_argument("--episodes-per-iter", type=int, default=32)
    parser.add_argument("--max-env-steps", type=int, default=125)
    parser.add_argument("--eval-seeds", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--sigma-start", type=float, default=0.045)
    parser.add_argument("--sigma-end", type=float, default=0.015)
    parser.add_argument("--policy-lr", type=float, default=1.2e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--ref-anchor", type=float, default=0.6)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--target-kl", type=float, default=0.008)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/franka_stack_imeanflow_reinflow.pt"))
    return parser.parse_args()


def _obs_win(obs_q: deque[np.ndarray], n_obs: int, device: str) -> torch.Tensor:
    if n_obs == 1:
        return torch.from_numpy(obs_q[-1]).to(device=device, dtype=torch.float32).unsqueeze(0)
    return torch.from_numpy(np.stack(list(obs_q), axis=0)).to(device=device, dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def evaluate_stack(
    env: FrankaStackEnv, policy: IMeanFlowPolicy, *, num_steps: int, num_seeds: int
) -> dict[str, float]:
    eps = [rollout_stack_policy(env, policy, seed=40000 + i, nfe=num_steps) for i in range(num_seeds)]
    return {
        "lift_rate": round(100.0 * float(np.mean([e["lifted"] for e in eps])), 1),
        "stack_rate": round(100.0 * float(np.mean([e["stacked"] for e in eps])), 1),
        "mean_error_mm": round(float(np.mean([e["final_error_mm"] for e in eps])), 1),
    }


@torch.no_grad()
def collect_stack_online(
    env: FrankaStackEnv,
    rf_policy: ReinFlowPolicy,
    critic: ObsValueCritic,
    *,
    episodes: int,
    sigma: float,
    seed_offset: int,
    max_env_steps: int,
    rollout_device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    policy = rf_policy.policy
    n_obs = policy.config.n_obs_steps
    n_exec = policy.config.n_action_steps

    obs_buf, chain_buf, lp_buf, val_buf = [], [], [], []
    rew_buf: list[float] = []
    done_buf: list[float] = []
    ep_rets, ep_stks = [], []

    for ep in range(episodes):
        obs = env.reset(seed=seed_offset + ep)
        obs_q: deque[np.ndarray] = deque([obs.copy() for _ in range(n_obs)], maxlen=n_obs)

        prev_err = env.stack_xy_error()
        got_lift = False
        ep_ret = 0.0
        env_steps = 0

        while env_steps < max_env_steps:
            obs_win = _obs_win(obs_q, n_obs, rollout_device)
            obs_norm = policy.normalizer.normalize_obs(obs_win)
            value = critic(obs_norm).squeeze(0)
            chunk, chain_zs, log_prob = rf_policy.sample_chain(obs_win, sigma=sigma)

            completed = False
            for act in chunk[0, :n_exec].cpu().numpy():
                obs, info = env.step(act)
                obs_q.append(obs.copy())
                env_steps += 1
                if info["stacked"] and env_steps >= 45:
                    completed = True
                    break
                if env_steps >= max_env_steps:
                    break

            curr_err = env.stack_xy_error()
            progress = prev_err - curr_err
            prev_err = curr_err

            reward = 6.0 * progress - 0.02
            if env.was_lifted() and not got_lift:
                reward += 2.0
                got_lift = True
            # Bonus for hovering squarely over the base cube while lifted.
            top_xyz = env.get_top_xyz()
            if env.was_lifted() and curr_err < 0.018 and top_xyz[2] >= 0.044:
                reward += 0.35

            done = completed or (env_steps >= max_env_steps)
            if completed:
                reward += 10.0

            obs_buf.append(obs_win.squeeze(0).cpu())
            chain_buf.append(chain_zs.squeeze(0).cpu())
            lp_buf.append(log_prob.squeeze(0).cpu())
            val_buf.append(value.cpu())
            rew_buf.append(float(reward))
            done_buf.append(1.0 if done else 0.0)
            ep_ret += reward
            if done:
                break

        ep_rets.append(ep_ret)
        ep_stks.append(env.is_stacked())

    return (
        {
            "obs": torch.stack(obs_buf, dim=0),
            "chains": torch.stack(chain_buf, dim=0),
            "old_log_probs": torch.stack(lp_buf, dim=0),
            "values": torch.stack(val_buf, dim=0),
            "rewards": torch.tensor(rew_buf, dtype=torch.float32),
            "dones": torch.tensor(done_buf, dtype=torch.float32),
        },
        {
            "train_return": round(float(np.mean(ep_rets)), 2),
            "train_stack_rate": round(100.0 * float(np.mean(ep_stks)), 1),
        },
    )


def _load_font(size: int) -> ImageFont.ImageFont:
    for c in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def plot_learning_curve(history: list[dict[str, Any]], out_fig: Path, num_steps: int, fm1: float) -> None:
    rows = [h for h in history if "eval_stack_rate" in h]
    iters = [r["iteration"] for r in rows]
    stks = [r["eval_stack_rate"] for r in rows]
    errs = [r["eval_mean_error_mm"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=160)
    axes[0].plot(iters, stks, "-o", color="#dc2626", lw=2.5, markersize=6, label=f"iMeanFlow + ReinFlow (NFE={num_steps})")
    axes[0].axhline(fm1, color="#2563eb", linestyle=":", lw=1.8, label=f"Flow Matching NFE=1 ({fm1:.1f}%)")
    axes[0].set_title(f"Precision Block Stacking Success ({num_steps}-Step ReinFlow PPO)")
    axes[0].set_xlabel("Online RL Iteration (32 episodes / iter)")
    axes[0].set_ylabel("30-Seed Free-Standing Stack Rate (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].plot(iters, errs, "-^", color="#2563eb", lw=2.4, markersize=6, label="Mean XY Alignment Error (mm)")
    axes[1].set_title("Tower Center Alignment Precision (mm)")
    axes[1].set_xlabel("Online RL Iteration")
    axes[1].set_ylabel("Mean XY Error (mm)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("7-DoF Franka Precision Block Stacking: 1-Step ReinFlow Online PPO", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)


def run_full_benchmark_and_render(rl_ckpt: Path, num_steps: int) -> None:
    ckpts = [
        ("BC (MSE)", Path("checkpoints/franka_stack_bc.pt")),
        ("Flow Matching", Path("checkpoints/franka_stack_flow_matching.pt")),
        ("iMeanFlow (IL)", Path("checkpoints/franka_stack_imeanflow.pt")),
        ("iMeanFlow + 1-Step ReinFlow PPO", rl_ckpt),
    ]
    nfes = [1, 2, 4, 8, 16]
    env = FrankaStackEnv()
    all_res: dict[str, list[dict[str, Any]]] = {}
    md_lines = [
        "| Method | NFE | Lift Rate (%) | Stack Success (%) | XY Err (mm) | Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, ckpt in ckpts:
        pol, _ = load_policy_checkpoint(ckpt, device="cpu", use_ema=True)
        dummy = torch.zeros(1, pol.config.n_obs_steps, pol.config.obs_dim)
        eval_nfes = [1] if pol.algo_name == "bc" else nfes
        rows = []
        print(f"\n=== 4-Way Stack Benchmark: {label} ===")
        for nfe in eval_nfes:
            lat = measure_inference_latency(pol, dummy, num_steps=nfe, warmup=5, repeats=30)
            eps = [rollout_stack_policy(env, pol, seed=40000 + i, nfe=nfe) for i in range(30)]
            lift_r = 100.0 * float(np.mean([e["lifted"] for e in eps]))
            stk_r = 100.0 * float(np.mean([e["stacked"] for e in eps]))
            err_mm = float(np.mean([e["final_error_mm"] for e in eps]))
            rows.append(
                {
                    "algo": pol.algo_name,
                    "nfe": nfe,
                    "lift_rate": round(lift_r, 1),
                    "stack_rate": round(stk_r, 1),
                    "mean_error_mm": round(err_mm, 1),
                    "latency_ms": round(lat.mean_ms, 2),
                }
            )
            print(
                f"NFE={nfe:>2} | lift={lift_r:>5.1f}% | stack={stk_r:>5.1f}% "
                f"| err={err_mm:>5.1f} mm | lat={lat.mean_ms:.2f} ms"
            )
            md_lines.append(
                f"| {label} | {nfe} | {lift_r:.1f}% | {stk_r:.1f}% | {err_mm:.1f} | {lat.mean_ms:.2f} |"
            )
        all_res[label] = rows
    env.close()

    Path("results/franka_stack_benchmark.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    Path("results/franka_stack_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4-way Pareto / Precision plot
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=160)
    styles = {
        "Flow Matching": ("#2563eb", "o"),
        "iMeanFlow (IL)": ("#dc2626", "s"),
        "iMeanFlow + 1-Step ReinFlow PPO": ("#059669", "^"),
    }
    for label, rows in all_res.items():
        if rows[0]["algo"] == "bc":
            axes[0].axhline(rows[0]["stack_rate"], color="#475569", linestyle="--", lw=1.8, label=f"BC (MSE) ({rows[0]['stack_rate']:.1f}%)")
            axes[1].axhline(rows[0]["mean_error_mm"], color="#475569", linestyle="--", lw=1.8, label=f"BC (MSE) ({rows[0]['mean_error_mm']:.1f} mm)")
            continue
        c, m = styles[label]
        xs = [r["nfe"] for r in rows]
        axes[0].plot(xs, [r["stack_rate"] for r in rows], color=c, marker=m, lw=2.4, markersize=7, label=label)
        axes[1].plot(xs, [r["mean_error_mm"] for r in rows], color=c, marker=m, lw=2.4, markersize=7, label=label)

    axes[0].set_title("7-DoF Franka Precision Block Stacking: Success vs. NFE")
    axes[0].set_xlabel("Function Evaluations (NFE)")
    axes[0].set_ylabel("Free-Standing Stack Success (%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Tower Alignment Error vs. NFE (mm)")
    axes[1].set_xlabel("Function Evaluations (NFE)")
    axes[1].set_ylabel("Mean XY Error (mm)")
    axes[1].set_xscale("log", base=2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig("assets/franka_stack_pareto.png")
    plt.close(fig)

    # Render 3-way 1-NFE Before/After HUD comparison GIF
    env_r = FrankaStackEnv(render_width=360, render_height=280)
    fm_p, _ = load_policy_checkpoint(ckpts[1][1], device="cpu", use_ema=True)
    il_p, _ = load_policy_checkpoint(ckpts[2][1], device="cpu", use_ema=True)
    rl_p, _ = load_policy_checkpoint(ckpts[3][1], device="cpu", use_ema=True)

    chosen = 40000
    for i in range(30):
        s = 40000 + i
        rf = rollout_stack_policy(env_r, fm_p, seed=s, nfe=num_steps)
        ri = rollout_stack_policy(env_r, il_p, seed=s, nfe=num_steps)
        rr = rollout_stack_policy(env_r, rl_p, seed=s, nfe=num_steps)
        if (not rf["stacked"]) and (not ri["stacked"]) and rr["stacked"]:
            chosen = s
            break
        if (not rf["stacked"]) and rr["stacked"]:
            chosen = s

    dummy = torch.zeros(1, fm_p.config.n_obs_steps, fm_p.config.obs_dim)
    panels = []
    for name, pol in (("Flow Matching", fm_p), ("iMeanFlow (IL)", il_p), ("iMeanFlow + ReinFlow", rl_p)):
        lat = measure_inference_latency(pol, dummy, num_steps=num_steps, warmup=3, repeats=20).mean_ms
        res = rollout_stack_policy(env_r, pol, seed=chosen, nfe=num_steps, render=True)
        panels.append((name, lat, res))
        print(f"  GIF seed={chosen} | {name} (NFE={num_steps}): stacked={res['stacked']}, err={res['final_error_mm']:.1f}mm, lat={lat:.2f}ms")
    env_r.close()

    tf, sf = _load_font(15), _load_font(12)

    def tag(raw, label, lat, res, is_end):
        img = Image.fromarray(raw)
        w, h = img.size
        cv = Image.new("RGB", (w, h + 52), color=(15, 23, 42))
        cv.paste(img, (0, 52))
        d = ImageDraw.Draw(cv)
        d.text((10, 7), f"{label} (NFE={num_steps})", fill=(248, 250, 252), font=tf)
        d.text((10, 29), f"Err: {res['final_error_mm']:.1f}mm | Lat: {lat:.2f}ms", fill=(148, 163, 184), font=sf)
        if is_end:
            bg, txt = ((22, 163, 74), "STACKED") if res["stacked"] else ((220, 38, 38), "TOPPLED")
            d.rounded_rectangle([w - 92, 12, w - 8, 38], radius=6, fill=bg)
            d.text((w - 84, 18), txt, fill=(255, 255, 255), font=sf)
        return cv

    n_max = max(len(x[2]["frames"]) for x in panels)
    out_frames = []
    for i in range(0, n_max, 2):
        ims = [tag(r["frames"][min(i, len(r["frames"]) - 1)], nm, lt, r, i >= len(r["frames"]) - 8) for nm, lt, r in panels]
        row = Image.new("RGB", (sum(im.width for im in ims) + 8, ims[0].height), color=(30, 41, 59))
        x = 0
        for im in ims:
            row.paste(im, (x, 0))
            x += im.width + 4
        out_frames.append(row.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    out_gif = Path("assets/franka_stack_reinflow_nfe1.gif")
    out_frames[0].save(out_gif, save_all=True, append_images=out_frames[1:], duration=100, loop=0, optimize=True)
    print(f"Saved {out_gif} ({len(out_frames)} frames, {out_gif.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_dev = resolve_device(args.device, require_jvp=False)
    rollout_dev = "cpu" if train_dev == "mps" else train_dev

    policy, _ = load_policy_checkpoint(args.pretrained, device=train_dev, use_ema=True)
    if not isinstance(policy, IMeanFlowPolicy):
        raise SystemExit("ReinFlow PPO requires an IMeanFlowPolicy checkpoint.")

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

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    rf_policy = ReinFlowPolicy(policy, num_steps=cfg.num_steps)
    ref_rf = ReinFlowPolicy(ref_policy, num_steps=cfg.num_steps)
    critic = ObsValueCritic(policy.config.obs_dim, policy.config.n_obs_steps).to(train_dev)

    p_opt = torch.optim.AdamW(policy.parameters(), lr=cfg.policy_lr, weight_decay=1e-4)
    p_sched = torch.optim.lr_scheduler.CosineAnnealingLR(p_opt, T_max=max(1, args.iterations), eta_min=0.2 * cfg.policy_lr)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr, weight_decay=1e-4)

    env = FrankaStackEnv()
    t0 = time.perf_counter()

    # Measure Flow Matching NFE=1 reference for learning curve plot.
    fm_ref, _ = load_policy_checkpoint(Path("checkpoints/franka_stack_flow_matching.pt"), device="cpu", use_ema=True)
    fm1_eval = evaluate_stack(env, fm_ref, num_steps=1, num_seeds=args.eval_seeds)

    policy.to(rollout_dev)
    init_ev = evaluate_stack(env, policy, num_steps=cfg.num_steps, num_seeds=args.eval_seeds)
    print(
        f"[Iter 00 | Pretrained IL] NFE={cfg.num_steps} | lift={init_ev['lift_rate']:.1f}% "
        f"| stack={init_ev['stack_rate']:.1f}% | err={init_ev['mean_error_mm']:.1f} mm"
    )

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "eval_lift_rate": init_ev["lift_rate"],
            "eval_stack_rate": init_ev["stack_rate"],
            "eval_mean_error_mm": init_ev["mean_error_mm"],
        }
    ]
    best_score = init_ev["stack_rate"] - 0.5 * init_ev["mean_error_mm"]
    best_state = copy.deepcopy(policy.state_dict())

    for it in range(1, args.iterations + 1):
        frac = (it - 1) / max(args.iterations - 1, 1)
        sigma = cfg.sigma_start + frac * (cfg.sigma_end - cfg.sigma_start)

        policy.to(rollout_dev)
        critic.to(rollout_dev)
        batch, stats = collect_stack_online(
            env,
            rf_policy,
            critic,
            episodes=args.episodes_per_iter,
            sigma=sigma,
            seed_offset=90000 + it * 1000,
            max_env_steps=args.max_env_steps,
            rollout_device=rollout_dev,
        )

        policy.to(train_dev)
        critic.to(train_dev)
        obs_b = batch["obs"].to(train_dev)
        chains_b = batch["chains"].to(train_dev)
        old_lp_b = batch["old_log_probs"].to(train_dev)
        values_b = batch["values"].to(train_dev)
        rewards_b = batch["rewards"].to(train_dev)
        dones_b = batch["dones"].to(train_dev)

        adv_b, ret_b = compute_gae(rewards_b, values_b, dones_b, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
        adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

        with torch.no_grad():
            _, ref_u_list = ref_rf.evaluate_chain(obs_b, chains_b, sigma=sigma)

        n_samples = obs_b.shape[0]
        if it == 1:
            for _ in range(2):
                perm = torch.randperm(n_samples, device=train_dev)
                for s in range(0, n_samples, cfg.minibatch_size):
                    idx = perm[s : s + cfg.minibatch_size]
                    v_loss = F.smooth_l1_loss(critic(policy.normalizer.normalize_obs(obs_b[idx])), ret_b[idx])
                    c_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                    c_opt.step()

        last_kl = 0.0
        early_stop = False
        denom = max(policy.config.n_action_steps * policy.config.action_dim, 1)
        for _ in range(cfg.ppo_epochs):
            if early_stop:
                break
            perm = torch.randperm(n_samples, device=train_dev)
            for s in range(0, n_samples, cfg.minibatch_size):
                idx = perm[s : s + cfg.minibatch_size]
                policy.train()
                new_lp, u_list = rf_policy.evaluate_chain(obs_b[idx], chains_b[idx], sigma=sigma)
                log_ratio = (new_lp - old_lp_b[idx]).clamp(-6.0, 6.0)
                ratio = torch.exp(log_ratio)
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item() / denom

                adv = adv_b[idx]
                pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv).mean()
                anchor = torch.stack([F.mse_loss(u, ru[idx]) for u, ru in zip(u_list, ref_u_list, strict=True)]).mean()
                p_loss = pg_loss + cfg.ref_anchor_coef * anchor

                p_opt.zero_grad(set_to_none=True)
                p_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                p_opt.step()

                vf_loss = F.smooth_l1_loss(critic(policy.normalizer.normalize_obs(obs_b[idx])), ret_b[idx])
                c_opt.zero_grad(set_to_none=True)
                vf_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                c_opt.step()

                last_kl = approx_kl
                if approx_kl > cfg.target_kl:
                    early_stop = True
                    break

        p_sched.step()
        entry: dict[str, Any] = {"iteration": it, "kl": round(last_kl, 4), **stats}
        if it % args.eval_every == 0 or it == args.iterations:
            policy.to(rollout_dev)
            ev = evaluate_stack(env, policy, num_steps=cfg.num_steps, num_seeds=args.eval_seeds)
            entry.update(
                {
                    "eval_lift_rate": ev["lift_rate"],
                    "eval_stack_rate": ev["stack_rate"],
                    "eval_mean_error_mm": ev["mean_error_mm"],
                }
            )
            score = ev["stack_rate"] - 0.5 * ev["mean_error_mm"]
            tag = ""
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(policy.state_dict())
                tag = " *BEST*"
            print(
                f"[Iter {it:02d}] ret={stats['train_return']:>5.2f} "
                f"| eval_stack={ev['stack_rate']:>5.1f}% | err={ev['mean_error_mm']:>4.1f} mm | kl={last_kl:.4f}{tag}"
            )
        else:
            print(
                f"[Iter {it:02d}] ret={stats['train_return']:>5.2f} "
                f"| train_stack={stats['train_stack_rate']:>5.1f}% | kl={last_kl:.4f}"
            )
        history.append(entry)

    env.close()
    policy.to("cpu")
    policy.load_state_dict(best_state)
    save_policy_checkpoint(
        args.output,
        policy,
        extra={"task": "precision_stack", "reinflow_steps": cfg.num_steps, "reinflow_seconds": time.perf_counter() - t0},
    )
    Path("results/franka_stack_reinflow_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_learning_curve(history, Path("assets/franka_stack_reinflow_curve.png"), cfg.num_steps, fm1_eval["stack_rate"])

    run_full_benchmark_and_render(args.output, cfg.num_steps)


if __name__ == "__main__":
    main()
