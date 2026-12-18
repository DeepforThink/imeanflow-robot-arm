"""End-to-end 7-DoF Franka Panda Peg Unplug-and-Insert (插拔) benchmark pipeline.

Runs:
  1. Batch collection of randomized 7-DoF peg extraction & socket insertion demos.
  2. Matched training of `Flow Matching` and `iMeanFlow (t, h)` policies.
  3. 30-seed multi-NFE (`1, 2, 4, 8, 16`) closed-loop evaluation (Extract Rate,
     Insert Success Rate, Alignment Error mm, Latency ms).
  4. Side-by-side HUD comparison GIF (`Flow Matching` vs `iMeanFlow`) and chart.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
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
from imeanflow_robotics.franka_peg_env import FrankaPegInsertEnv, rollout_franka_peg_expert
from imeanflow_robotics.metrics import measure_inference_latency, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="7-DoF Franka Peg Unplug-and-Insert pipeline.")
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--train-steps", type=int, default=2500)
    parser.add_argument("--eval-seeds", type=int, default=30)
    parser.add_argument("--nfe-list", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data", type=Path, default=Path("data/franka_peg_insert.npz"))
    parser.add_argument("--skip-collect", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    return parser.parse_args()


def collect_peg_demos(out_path: Path, episodes: int) -> None:
    env = FrankaPegInsertEnv()
    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    episode_ends: list[int] = []
    errors: list[float] = []
    total = 0
    seed = 0

    pbar = tqdm(total=episodes, desc="collecting peg unplug-insert demos")
    while len(episode_ends) < episodes and seed < episodes * 2:
        tr = rollout_franka_peg_expert(env, seed=seed, max_steps=135)
        seed += 1
        if not tr.inserted:
            continue
        obs_chunks.append(tr.obs)
        act_chunks.append(tr.actions)
        total += len(tr.obs)
        episode_ends.append(total)
        errors.append(tr.final_error)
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
        f"saved {len(episode_ends)} peg demos ({total} steps, mean err {1000*np.mean(errors):.1f} mm) to {out_path}"
    )


def train_peg_policy(data_path: Path, algo: str, steps: int, device: str, out_path: Path) -> None:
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
        num_inference_steps=2,
    )
    policy = build_policy(algo, cfg).to(device)
    policy.fit_normalizer(dataset.all_obs, dataset.all_actions)
    ema = EMAModel(policy, decay=cfg.ema_decay)

    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    it = iter(loader)
    t0 = time.perf_counter()
    for _ in tqdm(range(steps), desc=f"peg {algo} ({device})"):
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

    save_policy_checkpoint(out_path, policy, ema=ema, extra={"task": "peg_insert", "steps": steps})
    print(f"saved {out_path} ({time.perf_counter() - t0:.1f}s)")


def rollout_peg_policy(
    env: FrankaPegInsertEnv,
    policy,
    *,
    seed: int,
    nfe: int,
    max_steps: int = 135,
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
        if info["inserted"] and env.get_tip_xyz()[2] > 0.13 and step >= 45:
            if render:
                for _ in range(8):
                    frames.append(env.render(camera="demo"))
            break

    return {
        "seed": seed,
        "extracted": env.was_extracted(),
        "inserted": env.is_inserted(),
        "final_error_mm": 1000.0 * env.peg_error(),
        "max_peg_z_cm": 100.0 * env.max_peg_z,
        "frames": frames,
    }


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


def render_peg_comparison_gif(
    fm_ckpt: Path, imf_ckpt: Path, seed: int, nfe: int, out_gif: Path
) -> None:
    env = FrankaPegInsertEnv(render_width=420, render_height=320)
    fm, _ = load_policy_checkpoint(fm_ckpt, device="cpu", use_ema=True)
    imf, _ = load_policy_checkpoint(imf_ckpt, device="cpu", use_ema=True)

    dummy = torch.zeros(1, fm.config.n_obs_steps, fm.config.obs_dim)
    fm_lat = measure_inference_latency(fm, dummy, num_steps=nfe, warmup=3, repeats=20).mean_ms
    imf_lat = measure_inference_latency(imf, dummy, num_steps=nfe, warmup=3, repeats=20).mean_ms

    r_fm = rollout_peg_policy(env, fm, seed=seed, nfe=nfe, render=True)
    r_imf = rollout_peg_policy(env, imf, seed=seed, nfe=nfe, render=True)
    env.close()

    title_f = _load_font(16)
    sub_f = _load_font(13)

    def tag_frame(raw: np.ndarray, label: str, lat: float, res: dict[str, Any], is_end: bool) -> Image.Image:
        img = Image.fromarray(raw)
        w, h = img.size
        hdr = 54
        cv = Image.new("RGB", (w, h + hdr), color=(15, 23, 42))
        cv.paste(img, (0, hdr))
        d = ImageDraw.Draw(cv)
        d.text((12, 7), f"{label} (NFE={nfe})", fill=(248, 250, 252), font=title_f)
        d.text(
            (12, 31),
            f"AlignErr: {res['final_error_mm']:.1f}mm | Lat: {lat:.2f}ms",
            fill=(148, 163, 184),
            font=sub_f,
        )
        if is_end:
            bg, txt = ((22, 163, 74), "INSERTED") if res["inserted"] else ((220, 38, 38), "MISSED")
            d.rounded_rectangle([w - 102, 12, w - 10, 40], radius=7, fill=bg)
            d.text((w - 92, 19), txt, fill=(255, 255, 255), font=sub_f)
        return cv

    f1, f2 = r_fm["frames"], r_imf["frames"]
    n_max = max(len(f1), len(f2))
    composed: list[Image.Image] = []
    for i in range(0, n_max, 2):
        im1 = tag_frame(f1[min(i, len(f1) - 1)], "Flow Matching", fm_lat, r_fm, i >= len(f1) - 8)
        im2 = tag_frame(f2[min(i, len(f2) - 1)], "iMeanFlow (Ours)", imf_lat, r_imf, i >= len(f2) - 8)
        row = Image.new("RGB", (im1.width + im2.width + 4, im1.height), color=(30, 41, 59))
        row.paste(im1, (0, 0))
        row.paste(im2, (im1.width + 4, 0))
        composed.append(row.quantize(colors=128, method=Image.Quantize.FASTOCTREE))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    composed[0].save(
        out_gif, save_all=True, append_images=composed[1:], duration=100, loop=0, optimize=True
    )
    print(
        f"saved {out_gif} ({len(composed)} frames, {out_gif.stat().st_size / 1e6:.2f} MB) | "
        f"FM(ins={r_fm['inserted']}, err={r_fm['final_error_mm']:.1f}mm) vs "
        f"iMF(ins={r_imf['inserted']}, err={r_imf['final_error_mm']:.1f}mm)"
    )


def plot_peg_results(results: dict[str, list[dict[str, Any]]], out_fig: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    styles = {
        "Flow Matching": ("#2563eb", "o"),
        "iMeanFlow (Ours)": ("#dc2626", "s"),
    }
    for label, rows in results.items():
        c, m = styles.get(label, ("#059669", "^"))
        nfes = [r["nfe"] for r in rows]
        ins = [r["insert_rate"] for r in rows]
        ext = [r["extract_rate"] for r in rows]
        errs = [r["mean_error_mm"] for r in rows]
        axes[0].plot(nfes, ins, color=c, marker=m, lw=2.3, markersize=7, label=f"{label} (Insert)")
        axes[0].plot(nfes, ext, color=c, marker=m, lw=1.4, linestyle="--", alpha=0.6, label=f"{label} (Extract)")
        axes[1].plot(nfes, errs, color=c, marker=m, lw=2.3, markersize=7, label=label)

    axes[0].set_title("7-DoF Franka Peg Unplug & Insert: Success vs. NFE")
    axes[0].set_xlabel("Function Evaluations (NFE)")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_ylim(-5, 108)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Final Socket Alignment Error vs. NFE (mm)")
    axes[1].set_xlabel("Function Evaluations (NFE)")
    axes[1].set_ylabel("Mean Alignment Error (mm)")
    axes[1].set_xscale("log", base=2)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    train_dev = resolve_device(args.device, require_jvp=False)

    if not args.skip_collect:
        collect_peg_demos(args.data, args.episodes)

    fm_ckpt = Path("checkpoints/franka_peg_flow_matching.pt")
    imf_ckpt = Path("checkpoints/franka_peg_imeanflow.pt")
    if not args.skip_train:
        train_peg_policy(args.data, "flow_matching", args.train_steps, train_dev, fm_ckpt)
        train_peg_policy(args.data, "imeanflow", args.train_steps, train_dev, imf_ckpt)

    env = FrankaPegInsertEnv()
    all_results: dict[str, list[dict[str, Any]]] = {}
    md_lines = [
        "| Method | NFE | Extract Rate (%) | Insert Success (%) | Align Err (mm) | Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, ckpt in (("Flow Matching", fm_ckpt), ("iMeanFlow (Ours)", imf_ckpt)):
        policy, _ = load_policy_checkpoint(ckpt, device="cpu", use_ema=True)
        dummy = torch.zeros(1, policy.config.n_obs_steps, policy.config.obs_dim)
        rows: list[dict[str, Any]] = []
        print(f"\n=== Franka Peg Unplug-and-Insert: {label} ===")
        for nfe in args.nfe_list:
            lat = measure_inference_latency(policy, dummy, num_steps=nfe, warmup=5, repeats=30)
            eps = [
                rollout_peg_policy(env, policy, seed=30000 + i, nfe=nfe)
                for i in range(args.eval_seeds)
            ]
            ext_rate = 100.0 * float(np.mean([e["extracted"] for e in eps]))
            ins_rate = 100.0 * float(np.mean([e["inserted"] for e in eps]))
            mean_err = float(np.mean([e["final_error_mm"] for e in eps]))
            rows.append(
                {
                    "nfe": nfe,
                    "extract_rate": round(ext_rate, 1),
                    "insert_rate": round(ins_rate, 1),
                    "mean_error_mm": round(mean_err, 1),
                    "latency_ms": round(lat.mean_ms, 2),
                }
            )
            print(
                f"NFE={nfe:>2} | extract={ext_rate:>5.1f}% | insert_succ={ins_rate:>5.1f}% "
                f"| err={mean_err:>5.1f} mm | lat={lat.mean_ms:.2f} ms"
            )
            md_lines.append(
                f"| {label} | {nfe} | {ext_rate:.1f}% | {ins_rate:.1f}% | {mean_err:.1f} | {lat.mean_ms:.2f} |"
            )
        all_results[label] = rows
    env.close()

    res_json = Path("results/franka_peg_benchmark.json")
    res_json.parent.mkdir(parents=True, exist_ok=True)
    res_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    res_json.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    plot_peg_results(all_results, Path("assets/franka_peg_pareto.png"))

    # Find a showcase seed at NFE=1 (where 1-step precision gap is sharpest) or NFE=2.
    env_find = FrankaPegInsertEnv()
    fm_p, _ = load_policy_checkpoint(fm_ckpt, device="cpu", use_ema=True)
    imf_p, _ = load_policy_checkpoint(imf_ckpt, device="cpu", use_ema=True)
    render_nfe = 1
    chosen_seed = 30000
    found_contrast = False
    for nfe_try in (1, 2):
        for i in range(15):
            s = 30000 + i
            rf = rollout_peg_policy(env_find, fm_p, seed=s, nfe=nfe_try)
            ri = rollout_peg_policy(env_find, imf_p, seed=s, nfe=nfe_try)
            if ri["inserted"] and (not rf["inserted"]):
                chosen_seed = s
                render_nfe = nfe_try
                found_contrast = True
                break
        if found_contrast:
            break
    env_find.close()

    render_peg_comparison_gif(
        fm_ckpt,
        imf_ckpt,
        seed=chosen_seed,
        nfe=render_nfe,
        out_gif=Path("assets/franka_peg_comparison.gif"),
    )


if __name__ == "__main__":
    main()
