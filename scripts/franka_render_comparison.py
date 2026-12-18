"""Render side-by-side HUD comparison animations for Franka Push-Block policies."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imeanflow_robotics.checkpoint import load_policy_checkpoint
from imeanflow_robotics.franka_env import (
    OBSTACLE_RADIUS,
    FrankaPushBlockEnv,
    FrankaPushExpert,
)
from imeanflow_robotics.metrics import (
    compute_action_smoothness,
    measure_inference_latency,
    resolve_device,
)


@dataclass
class PanelRollout:
    label: str
    nfe: int
    latency_ms: float
    chunk_hz: float
    frames: list[np.ndarray]
    block_xy: np.ndarray
    ee_xyz: np.ndarray
    target_xy: np.ndarray
    obstacle_xy: np.ndarray
    with_obstacle: bool
    errors_cm: list[float]
    success: bool
    hit_obstacle: bool
    smoothness_accel_sq: float


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def annotate_panel_frame(
    frame: np.ndarray,
    *,
    label: str,
    nfe: int,
    latency_ms: float,
    step: int,
    error_cm: float,
    success: bool,
    hit_obstacle: bool = False,
    perturbed_banner: bool = False,
) -> Image.Image:
    """Attach a crisp dark HUD header bar onto a rendered MuJoCo frame."""
    img = Image.fromarray(frame)
    w, h = img.size
    header_h = 58
    canvas = Image.new("RGB", (w, h + header_h), color=(15, 23, 42))
    canvas.paste(img, (0, header_h))

    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(17)
    sub_font = _load_font(13)

    title = f"{label}  (NFE={nfe})" if nfe > 0 else f"{label}  (Oracle)"
    draw.text((12, 8), title, fill=(248, 250, 252), font=title_font)

    lat_str = f"{latency_ms:.2f} ms" if latency_ms > 0 else "analytic"
    subtitle = f"Step {step:03d} | Err: {error_cm:.1f} cm | Lat: {lat_str}"
    draw.text((12, 34), subtitle, fill=(148, 163, 184), font=sub_font)

    if success:
        pill_bg, pill_text = (22, 163, 74), "SUCCESS"
    elif hit_obstacle:
        pill_bg, pill_text = (220, 38, 38), "OBSTACLE!"
    elif perturbed_banner:
        pill_bg, pill_text = (217, 119, 6), "PERTURBED"
    else:
        pill_bg, pill_text = (51, 65, 85), "RUNNING"

    pill_w = 104
    draw.rounded_rectangle(
        [w - pill_w - 10, 14, w - 10, 44],
        radius=8,
        fill=pill_bg,
    )
    draw.text((w - pill_w + 2, 22), pill_text, fill=(255, 255, 255), font=sub_font)
    return canvas


def run_panel_rollout(
    env: FrankaPushBlockEnv,
    *,
    label: str,
    checkpoint: Path | None,
    nfe: int,
    seed: int,
    max_steps: int,
    device: str,
    perturb_step: int = -1,
    camera: str = "demo",
) -> PanelRollout:
    obs = env.reset(seed=seed)
    target_xy = env.target_xy.copy()
    obstacle_xy = env.obstacle_xy.copy()
    policy = None
    expert = None
    latency_ms = 0.0
    chunk_hz = 0.0

    if checkpoint is not None:
        policy, _ = load_policy_checkpoint(checkpoint, device=device, use_ema=True)
        policy.reset()
        actual_nfe = 1 if policy.algo_name == "bc" else nfe
        dummy_obs = torch.zeros(1, policy.config.n_obs_steps, policy.config.obs_dim, device=device)
        if policy.config.n_obs_steps == 1:
            dummy_obs = dummy_obs.squeeze(1)
        lat = measure_inference_latency(policy, dummy_obs, num_steps=actual_nfe, warmup=3, repeats=20)
        latency_ms = lat.mean_ms
        chunk_hz = lat.chunk_hz
    else:
        actual_nfe = 0
        expert = FrankaPushExpert(with_obstacle=env.with_obstacle, side=1 if seed % 2 == 0 else -1)
        expert.reset(env.get_tip_xyz())

    torch.manual_seed(seed + 999)
    frames: list[np.ndarray] = []
    block_hist: list[np.ndarray] = []
    ee_hist: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    errors_cm: list[float] = []
    hit_obstacle = False

    for step in range(max_steps):
        perturbed_now = False
        if perturb_step >= 0 and step == perturb_step:
            rng = np.random.default_rng(seed + 77)
            delta = rng.choice([-1.0, 1.0], size=2) * np.array([0.025, 0.050])
            env.apply_block_perturbation(delta)
            obs = env.get_obs()
            perturbed_now = True

        err_cm = 100.0 * env.block_error()
        hit_now = env.is_hitting_obstacle()
        hit_obstacle = hit_obstacle or hit_now
        raw_frame = env.render(camera=camera)
        annotated = annotate_panel_frame(
            raw_frame,
            label=label,
            nfe=actual_nfe,
            latency_ms=latency_ms,
            step=step,
            error_cm=err_cm,
            success=env.is_success(),
            hit_obstacle=hit_now,
            perturbed_banner=perturbed_now or (perturb_step >= 0 and 0 <= step - perturb_step <= 8),
        )
        frames.append(np.asarray(annotated))
        block_hist.append(env.get_block_xy())
        ee_hist.append(env.get_tip_xyz())
        errors_cm.append(err_cm)

        if policy is not None:
            obs_t = torch.from_numpy(obs).to(device=policy.device, dtype=torch.float32)
            action = (
                policy.select_action(obs_t, num_steps=actual_nfe).squeeze(0).detach().cpu().numpy()
            )
        else:
            assert expert is not None
            action = expert.act(obs)
        actions.append(action)
        obs, info = env.step(action)
        if info["success"] and step >= 25:
            block_hist.append(env.get_block_xy())
            ee_hist.append(env.get_tip_xyz())
            errors_cm.append(100.0 * env.block_error())
            for extra in range(8):
                frames.append(
                    np.asarray(
                        annotate_panel_frame(
                            env.render(camera=camera),
                            label=label,
                            nfe=actual_nfe,
                            latency_ms=latency_ms,
                            step=step + 1 + extra,
                            error_cm=100.0 * env.block_error(),
                            success=env.is_success(),
                        )
                    )
                )
            break

    smooth = compute_action_smoothness(np.asarray(actions, dtype=np.float32))
    return PanelRollout(
        label=label,
        nfe=actual_nfe,
        latency_ms=latency_ms,
        chunk_hz=chunk_hz,
        frames=frames,
        block_xy=np.asarray(block_hist, dtype=np.float32),
        ee_xyz=np.asarray(ee_hist, dtype=np.float32),
        target_xy=target_xy.astype(np.float32),
        obstacle_xy=obstacle_xy.astype(np.float32),
        with_obstacle=env.with_obstacle,
        errors_cm=errors_cm,
        success=env.is_success(),
        hit_obstacle=hit_obstacle,
        smoothness_accel_sq=smooth.mean_accel_sq,
    )


def compose_side_by_side(panels: list[PanelRollout]) -> list[Image.Image]:
    """Synchronize panel lengths (holding last frame) and concatenate horizontally."""
    max_len = max(len(p.frames) for p in panels)
    divider_w = 4
    composed: list[Image.Image] = []
    for i in range(max_len):
        imgs = [Image.fromarray(p.frames[min(i, len(p.frames) - 1)]) for p in panels]
        total_w = sum(im.width for im in imgs) + divider_w * (len(imgs) - 1)
        h = imgs[0].height
        canvas = Image.new("RGB", (total_w, h), color=(30, 41, 59))
        x = 0
        for im in imgs:
            canvas.paste(im, (x, 0))
            x += im.width + divider_w
        composed.append(canvas)
    return composed


def save_trajectory_figure(panels: list[PanelRollout], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.6), dpi=150)
    if len(panels) == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels, strict=True):
        ax.set_xlim(0.30, 0.72)
        ax.set_ylim(-0.26, 0.26)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)

        target_circle = plt.Circle(
            (panel.target_xy[0], panel.target_xy[1]),
            0.058,
            color="#16a34a",
            alpha=0.24,
            label="target zone",
        )
        ax.add_patch(target_circle)
        if panel.with_obstacle:
            obs_circle = plt.Circle(
                (panel.obstacle_xy[0], panel.obstacle_xy[1]),
                OBSTACLE_RADIUS,
                color="#dc2626",
                alpha=0.85,
                label="obstacle",
            )
            ax.add_patch(obs_circle)

        ax.plot(panel.ee_xyz[:, 0], panel.ee_xyz[:, 1], "--", color="#2563eb", lw=1.4, label="fingertip")
        ax.plot(panel.block_xy[:, 0], panel.block_xy[:, 1], "-", color="#ea580c", lw=2.5, label="block")
        ax.scatter([panel.block_xy[0, 0]], [panel.block_xy[0, 1]], color="#64748b", s=45, label="start")
        ax.scatter([panel.block_xy[-1, 0]], [panel.block_xy[-1, 1]], color="#ea580c", s=70, zorder=5)
        ax.scatter([panel.target_xy[0]], [panel.target_xy[1]], color="#15803d", marker="*", s=160, zorder=6)

        status = "SUCCESS" if panel.success else ("OBSTACLE COLLISION" if panel.hit_obstacle else "MISS")
        title_nfe = f"NFE={panel.nfe}" if panel.nfe > 0 else "Oracle"
        ax.set_title(f"{panel.label} ({title_nfe})\n{status} | err {panel.errors_cm[-1]:.1f} cm")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render side-by-side Franka policy comparison.")
    parser.add_argument(
        "--panels",
        nargs="+",
        required=True,
        help="Panel specs as Label:checkpoint_path:nfe (use 'expert' as path for scripted oracle).",
    )
    parser.add_argument("--seed", type=int, default=10002)
    parser.add_argument("--max-steps", type=int, default=170)
    parser.add_argument("--no-obstacle", action="store_true")
    parser.add_argument("--perturb-step", type=int, default=-1)
    parser.add_argument("--camera", type=str, default="demo")
    parser.add_argument("--width", type=int, default=420)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-gif", type=Path, default=Path("assets/franka_comparison.gif"))
    parser.add_argument("--output-traj", type=Path, default=Path("assets/franka_comparison_traj.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device, require_jvp=False)
    env = FrankaPushBlockEnv(
        with_obstacle=not args.no_obstacle,
        render_width=args.width,
        render_height=args.height,
    )

    panels: list[PanelRollout] = []
    for spec in args.panels:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(f"Invalid --panels spec {spec!r}; expected Label:path:nfe")
        label, path_str, nfe_str = parts
        ckpt = None if path_str.lower() == "expert" else Path(path_str)
        panels.append(
            run_panel_rollout(
                env,
                label=label,
                checkpoint=ckpt,
                nfe=int(nfe_str),
                seed=args.seed,
                max_steps=args.max_steps,
                device=device,
                perturb_step=args.perturb_step,
                camera=args.camera,
            )
        )
    env.close()

    composed = compose_side_by_side(panels)
    args.output_gif.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = round(1000.0 / max(args.fps, 1))
    composed[0].save(
        args.output_gif,
        save_all=True,
        append_images=composed[1:],
        duration=duration_ms,
        loop=0,
    )
    save_trajectory_figure(panels, args.output_traj)

    print(f"Saved comparison GIF to {args.output_gif} ({len(composed)} frames)")
    print(f"Saved trajectory comparison plot to {args.output_traj}")
    for p in panels:
        print(
            f"  {p.label} (NFE={p.nfe}): success={p.success} | hit_obstacle={p.hit_obstacle} | "
            f"final_err={p.errors_cm[-1]:.2f} cm | lat={p.latency_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
