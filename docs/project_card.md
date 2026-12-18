# Project Card

## Project Name

iMeanFlow Robotics (Simulation Benchmark & Showcase)

## Scope

A self-contained, reproducible robotics imitation-learning project applying
no-CFG conditional **Improved Mean Flows (iMeanFlow)** to few-step action chunk
generation, evaluated end-to-end in simulation with a **7-DoF Franka Panda
MuJoCo Push-Block** benchmark, matched **Flow Matching** baseline, NFE/latency
Pareto analysis, side-by-side HUD comparison videos, and an interactive Gradio
demo.

## What This Repository Provides

- **Core Policy (`src/imeanflow_robotics/`)**:
  - No-CFG conditional `IMeanFlowPolicy` with explicit `(t, h)` dual-time
    conditioning, `h=0` consistent `v_head` supervision, JVP compound target,
    built-in `LinearNormalizer`, observation history (`n_obs_steps`), and `EMAModel`.
  - Matched-architecture `FlowMatchingPolicy` baseline for controlled NFE /
    latency / smoothness comparisons.
  - Optional `t_conditioning="h_only"` toggle for direct algorithm ablations.
- **7-DoF Franka Panda MuJoCo Suite (`franka_env.py` + `scripts/franka_*.py`)**:
  - Official MuJoCo Menagerie Franka Panda model with 6-DoF damped least-squares
    IK (top-down orientation stabilization, nullspace posture control, exact
    joint-limit indexing).
  - Closed-loop geometric expert for randomized batch demonstration collection.
  - Mid-episode block perturbation mode to test reactive closed-loop recovery.
  - Multi-NFE (`1, 2, 4, 8, 16`) quantitative benchmark generating JSON,
    Markdown tables, and Pareto Frontier figures.
  - Side-by-side HUD comparison renderer and Gradio interactive showcase app.
- **Lightweight Sandbox Demos**:
  - Synthetic arm NFE ablation (`scripts/nfe_benchmark.py`)
  - 2D planar arm (`scripts/sim_demo.py`) and 3D MuJoCo reaching (`scripts/mujoco_3d_demo.py`)
- **Cloud + Local Workflow**:
  - Turnkey Google Colab GPU notebook (`notebooks/colab_train_and_benchmark.ipynb`)
    for fast training and 50-seed evaluation, paired with lightweight local
    macOS (Apple Silicon) playback, unit tests, and interactive Gradio showcase.

## Honest Boundaries

- This release focuses exclusively on **simulation** (synthetic, 2D/3D, and
  7-DoF Franka Panda MuJoCo physics) rather than claiming real-robot deployment.
- State-based observations are used by default; visual camera encoders can be
  plugged into `IMeanFlowTransformer._encode_obs` as a natural next step.
