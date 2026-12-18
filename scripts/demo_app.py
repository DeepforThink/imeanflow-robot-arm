"""Interactive Gradio showcase for Franka Panda Multimodal Obstacle Push."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Gradio is required for the web showcase: pip install -e '.[demo]'") from exc

from franka_render_comparison import (
    compose_side_by_side,
    run_panel_rollout,
    save_trajectory_figure,
)

from imeanflow_robotics.franka_env import FrankaPushBlockEnv
from imeanflow_robotics.metrics import resolve_device


def discover_checkpoints(ckpt_dir: Path) -> dict[str, Path | None]:
    options: dict[str, Path | None] = {"Scripted Expert (Oracle)": None}
    if ckpt_dir.exists():
        for pt in sorted(ckpt_dir.glob("*.pt")):
            options[pt.stem] = pt
    return options


def build_demo(ckpt_dir: Path, device: str):
    options = discover_checkpoints(ckpt_dir)
    choices = list(options.keys())
    default_bc = next((c for c in choices if "bc" in c), choices[0])
    default_fm = next((c for c in choices if "flow_matching" in c), choices[0])
    default_imf = next((c for c in choices if "imeanflow" in c), choices[0])

    def run_single(
        policy_name: str,
        nfe: int,
        seed: int,
        with_obstacle: bool,
        enable_perturb: bool,
        perturb_step: int,
        camera: str,
    ):
        env = FrankaPushBlockEnv(with_obstacle=with_obstacle, render_width=480, render_height=360)
        try:
            panel = run_panel_rollout(
                env,
                label=policy_name,
                checkpoint=options.get(policy_name),
                nfe=int(nfe),
                seed=int(seed),
                max_steps=165,
                device=device,
                perturb_step=int(perturb_step) if enable_perturb else -1,
                camera=camera,
            )
        finally:
            env.close()

        tmp_dir = Path(tempfile.mkdtemp(prefix="imeanflow_demo_"))
        gif_path = tmp_dir / "rollout.gif"
        traj_path = tmp_dir / "traj.png"
        frames = compose_side_by_side([panel])
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=60, loop=0)
        save_trajectory_figure([panel], traj_path)

        status = (
            "SUCCESS"
            if panel.success
            else ("OBSTACLE COLLISION" if panel.hit_obstacle else "MISS")
        )
        summary = (
            f"### Rollout Metrics — `{policy_name}`\n"
            f"- **Outcome**: `{status}`\n"
            f"- **NFE**: `{panel.nfe}`\n"
            f"- **Final Block Error**: `{panel.errors_cm[-1]:.2f} cm`\n"
            f"- **Inference Latency**: `{panel.latency_ms:.2f} ms / chunk` (`{panel.chunk_hz:.1f} Hz`)\n"
            f"- **Action Smoothness (Accel²)**: `{panel.smoothness_accel_sq:.6f}`"
        )
        return str(gif_path), str(traj_path), summary

    def run_three_way(
        p1_name: str,
        p1_nfe: int,
        p2_name: str,
        p2_nfe: int,
        p3_name: str,
        p3_nfe: int,
        seed: int,
        with_obstacle: bool,
        enable_perturb: bool,
        perturb_step: int,
        camera: str,
    ):
        env = FrankaPushBlockEnv(with_obstacle=with_obstacle, render_width=360, render_height=280)
        specs = [(p1_name, p1_nfe), (p2_name, p2_nfe), (p3_name, p3_nfe)]
        panels = []
        try:
            for name, nfe in specs:
                panels.append(
                    run_panel_rollout(
                        env,
                        label=name,
                        checkpoint=options.get(name),
                        nfe=int(nfe),
                        seed=int(seed),
                        max_steps=165,
                        device=device,
                        perturb_step=int(perturb_step) if enable_perturb else -1,
                        camera=camera,
                    )
                )
        finally:
            env.close()

        tmp_dir = Path(tempfile.mkdtemp(prefix="imeanflow_cmp_"))
        gif_path = tmp_dir / "compare.gif"
        traj_path = tmp_dir / "compare_traj.png"
        frames = compose_side_by_side(panels)
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=60, loop=0)
        save_trajectory_figure(panels, traj_path)

        rows = [
            "| Policy | NFE | Outcome | Obstacle Hit | Final Error (cm) | Latency (ms) | Smoothness |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |",
        ]
        for p in panels:
            outcome = "SUCCESS" if p.success else ("COLLISION" if p.hit_obstacle else "MISS")
            rows.append(
                f"| `{p.label}` | {p.nfe} | {outcome} | {'YES' if p.hit_obstacle else 'NO'} "
                f"| {p.errors_cm[-1]:.2f} | {p.latency_ms:.2f} | {p.smoothness_accel_sq:.6f} |"
            )
        return str(gif_path), str(traj_path), "\n".join(rows)

    with gr.Blocks(title="iMeanFlow Robotics — Franka Multimodal Showcase") as demo:
        gr.Markdown(
            "# iMeanFlow Robotics — Franka Panda Multimodal Obstacle Push\n"
            "Live 3-way comparison showing why **deterministic BC** averages left/right paths into "
            "the crimson obstacle, **Flow Matching (NFE=2)** struggles on curved bimodal ODEs, and "
            "**iMeanFlow (NFE=2)** routes cleanly around the obstacle in 2 network evaluations."
        )

        with gr.Tab("3-Way Head-to-Head Comparison"):
            with gr.Row():
                with gr.Column():
                    p1_dd = gr.Dropdown(choices, value=default_bc, label="Panel 1 (e.g. BC)")
                    p1_nfe = gr.Radio([1, 2, 4, 8, 16], value=1, label="Panel 1 NFE")
                with gr.Column():
                    p2_dd = gr.Dropdown(choices, value=default_fm, label="Panel 2 (e.g. Flow Matching)")
                    p2_nfe = gr.Radio([1, 2, 4, 8, 16], value=2, label="Panel 2 NFE")
                with gr.Column():
                    p3_dd = gr.Dropdown(choices, value=default_imf, label="Panel 3 (e.g. iMeanFlow)")
                    p3_nfe = gr.Radio([1, 2, 4, 8, 16], value=2, label="Panel 3 NFE")
            with gr.Row():
                cmp_seed = gr.Number(value=10002, precision=0, label="Task Seed")
                cmp_obs = gr.Checkbox(value=True, label="Central Obstacle (Multimodal Task)")
                cmp_perturb = gr.Checkbox(value=False, label="Mid-Episode Block Perturbation")
                cmp_pstep = gr.Slider(20, 80, value=45, step=5, label="Perturbation Step")
                cmp_cam = gr.Radio(["demo", "top"], value="demo", label="Camera")
            cmp_btn = gr.Button("Run 3-Way Comparison", variant="primary")
            cmp_gif = gr.Image(label="Synchronized Franka Panda MuJoCo Rollout")
            with gr.Row():
                cmp_traj = gr.Image(label="Top-Down Tabletop Trajectories")
                cmp_md = gr.Markdown()
            cmp_btn.click(
                run_three_way,
                inputs=[
                    p1_dd, p1_nfe, p2_dd, p2_nfe, p3_dd, p3_nfe,
                    cmp_seed, cmp_obs, cmp_perturb, cmp_pstep, cmp_cam,
                ],
                outputs=[cmp_gif, cmp_traj, cmp_md],
            )

        with gr.Tab("Single Policy Explorer"):
            with gr.Row():
                s_dd = gr.Dropdown(choices, value=default_imf, label="Policy")
                s_nfe = gr.Radio([1, 2, 4, 8, 16], value=2, label="NFE")
                s_seed = gr.Number(value=10001, precision=0, label="Task Seed")
                s_cam = gr.Radio(["demo", "top"], value="demo", label="Camera")
            with gr.Row():
                s_obs = gr.Checkbox(value=True, label="Central Obstacle (Multimodal Task)")
                s_perturb = gr.Checkbox(value=False, label="Mid-Episode Block Perturbation")
                s_pstep = gr.Slider(20, 80, value=45, step=5, label="Perturbation Step")
            s_btn = gr.Button("Run Rollout", variant="primary")
            with gr.Row():
                s_gif = gr.Image(label="Franka Panda Rollout")
                s_traj = gr.Image(label="Top-Down Trajectory")
            s_md = gr.Markdown()
            s_btn.click(
                run_single,
                inputs=[s_dd, s_nfe, s_seed, s_obs, s_perturb, s_pstep, s_cam],
                outputs=[s_gif, s_traj, s_md],
            )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Gradio Franka Panda showcase.")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device, require_jvp=False)
    demo = build_demo(args.checkpoints_dir, device=device)
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
