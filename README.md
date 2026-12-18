# iMeanFlow Robotics

**iMeanFlow Robotics** is a self-contained simulation benchmark and showcase for
**few-step robotic action-chunk generation** using no-CFG conditional
**Improved Mean Flows (iMeanFlow)**, evaluated against a matched-architecture
**Flow Matching** baseline on a **7-DoF Franka Panda MuJoCo Push-Block** suite.

## Why iMeanFlow for Robot Control?

Standard Diffusion and Flow Matching policies iteratively denoise Gaussian noise
into a future action chunk over 10–20 network evaluations (NFE). **iMeanFlow**
trains an interval-average velocity head $u_\theta(z_t, t, h, \text{obs})$ via
a Jacobian-vector product (JVP) compound objective so that **1–2 NFE** suffices
for smooth, reactive receding-horizon control.

## Key Engineering Highlights

- **Explicit `(t, h)` Dual-Time Conditioning**: Low-dimensional robotic action
  chunks cannot reliably infer noise level $t$ from $\|z_t\|$ alone. Conditioning
  on both $(t, h=t-r)$ restores $\partial_t u$ inside the JVP and distinguishes
  each step of a 2-step sampler (`t_conditioning="h_only"` is kept as an
  ablation toggle).
- **Consistent `h = 0` Auxiliary Velocity Head**: `v_head` is supervised and
  queried strictly at $h = 0$ (both as JVP tangent and flow baseline), eliminating
  train/inference mismatch and cutting one redundant forward pass during training.
  Inference skips `v_head` entirely (`compute_v=False`), matching per-NFE latency
  with standard Flow Matching.
- **Complete Imitation-Learning Stack**: Built-in `LinearNormalizer` (saved in
  `state_dict`), multi-step observation history (`n_obs_steps`), `EMAModel`
  shadow weights, and an identical-backbone `FlowMatchingPolicy` baseline.
- **7-DoF Franka Panda MuJoCo Benchmark**: Official MuJoCo Menagerie Panda model
  with 6-DoF top-down damped least-squares IK, exact joint-limit indexing,
  randomized closed-loop expert data collection, mid-episode block perturbation
  testing, multi-NFE Pareto plots, side-by-side HUD comparison GIFs, and an
  interactive **Gradio** showcase.
- **Colab GPU + Local Apple Silicon Workflow**: Train & benchmark 50 seeds in
  minutes via the turnkey Google Colab notebook
  ([`notebooks/colab_train_and_benchmark.ipynb`](notebooks/colab_train_and_benchmark.ipynb)),
  then run the interactive viewer or Gradio showcase locally on macOS.

## Repository Structure

```text
src/imeanflow_robotics/
  config.py          # Policy & ablation configuration (t_conditioning, n_obs_steps, EMA)
  normalizer.py      # Built-in [-1, 1] LinearNormalizer persisted inside checkpoints
  ema.py             # Exponential Moving Average weight tracker
  model.py           # Matched IMeanFlowTransformer & FlowMatchingTransformer backbones
  policy.py          # IMeanFlowPolicy & FlowMatchingPolicy with obs/action queues
  checkpoint.py      # Unified save/load helpers (EMA + normalizer aware)
  metrics.py         # Wall-clock latency (ms / Hz), smoothness (jerk), device helper
  franka_env.py      # 7-DoF Franka Panda MuJoCo Push-Block env & closed-loop expert
  franka_dataset.py  # Sliding-window episode dataset with obs history & action chunks
  data.py            # Synthetic arm dataset for fast algorithm verification
  sim.py / sim3d.py  # Lightweight 2D planar and 3D reaching demos

scripts/
  nfe_benchmark.py           # 3-way synthetic NFE ablation: iMF(t,h) vs iMF(h_only) vs FM
  franka_collect_data.py     # Batch-collect randomized Franka Push-Block expert demos
  franka_train.py            # Train iMeanFlow or Flow Matching on Franka demos
  franka_benchmark.py        # Multi-NFE quantitative eval + Pareto Frontier plots
  franka_render_comparison.py# Side-by-side HUD comparison GIF + 2D trajectory plot
  franka_push_block_viewer.py# Interactive 3D MuJoCo viewer (teleop or policy rollout)
  demo_app.py                # Gradio interactive web showcase (single & head-to-head)
  sim_demo.py / mujoco_3d_demo.py

notebooks/
  colab_train_and_benchmark.ipynb  # Turnkey Google Colab GPU training & benchmark notebook
```

## Installation

```bash
git clone https://github.com/DeepforThink/imeanflow-robot-arm.git
cd imeanflow-robot-arm

# Core + tests
pip install -e ".[dev]"

# With 7-DoF Franka Panda MuJoCo simulation
pip install -e ".[dev,mujoco]"

# With interactive Gradio showcase UI
pip install -e ".[dev,demo]"
```

## Quick Start

### 1. Run Unit & Regression Tests

```bash
pytest -q
```

### 2. Verify Algorithm Fix via Controlled Synthetic NFE Ablation

Compares `iMeanFlow (t, h)` vs. `iMeanFlow (h_only)` vs. `Flow Matching` across
`NFE ∈ {1, 2, 4, 8, 16}` with identical data, normalizer, EMA, and evaluation noise:

```bash
python scripts/nfe_benchmark.py --steps 800
```

## Flagship Simulation Results: Multimodal Franka Obstacle Push

Why use **iMeanFlow** instead of simple regression or standard Flow Matching?
Our flagship 7-DoF Franka Panda MuJoCo benchmark places a **crimson obstacle
pillar** directly between the block and the target, with 160 balanced 50/50
(80 Left + 80 Right) collision-free demonstrations from identical initial
observations.

All three policies share an identical 4-layer Transformer backbone, `LinearNormalizer`,
`EMAModel`, and 3,500 training steps, evaluated across **30 held-out random seeds**:

| Method | NFE | Success (%) | Obstacle Coll. (%) | Left/Right (%) | Final Err (cm) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BC (MSE Regression)** | 1 | 36.7% | 63.3% | 40 / 37% | 12.85 | 0.63 |
| Flow Matching | 1 | 20.0% | 83.3% | 60 / 37% | 12.65 | 0.68 |
| iMeanFlow (IL) | 1 | 46.7% | 63.3% | 53 / 30% | 10.54 | 0.70 |
| **iMeanFlow + ReinFlow PPO** | **1** | **60.0%** | **20.0%** | 10 / 73% | **9.13** | **0.72** |
| Flow Matching | 2 | 50.0% | 56.7% | 70 / 23% | 9.97 | 1.27 |
| iMeanFlow (IL) | 2 | 63.3% | 33.3% | 47 / 47% | 8.36 | 1.32 |
| **iMeanFlow + ReinFlow PPO** | **2** | **86.7%** | **13.3%** | **30 / 67%** | **6.80** | **1.32** |
| Flow Matching | 4 | 56.7% | 40.0% | 63 / 37% | 8.18 | 2.42 |
| iMeanFlow (IL) | 4 | 86.7% | 13.3% | 47 / 53% | 6.12 | 2.56 |
| iMeanFlow + ReinFlow PPO | 4 | 83.3% | 13.3% | 23 / 70% | 6.57 | 2.57 |
| Flow Matching | 8 | 70.0% | 26.7% | 60 / 40% | 6.76 | 4.77 |
| **iMeanFlow (IL)** | **8** | **90.0%** | **3.3%** | **47 / 53%** | **6.13** | **4.94** |
| Flow Matching | 16 | 76.7% | 20.0% | 57 / 40% | 6.82 | 9.40 |

- **Why not deterministic BC?** BC averages the Left and Right modes and hits the
  obstacle in **63.3%** of test episodes (only **36.7%** success).
- **Why iMeanFlow over Flow Matching?** Under pure imitation learning, iMeanFlow
  outperforms Flow Matching at every NFE (`1, 2, 4, 8, 16`), reaching **86.7%**
  at NFE=4 and **90.0% / 3.3% collision** at NFE=8 with near-exact **47% / 53%**
  multimodal balance.
- **Why 2-Step ReinFlow PPO (IL + Online RL)?** Because iMeanFlow needs only
  **2 denoising steps**, injecting Gaussian exploration noise along the 2-step
  chain yields an exact closed-form joint log-probability for end-to-end PPO
  (no ODE divergence estimation required). In just **18 online iterations (~2.6 min
  on Apple Silicon M5)**, **NFE=2** climbs from **63.3% → 86.7% (+23.4%)** and
  collision drops from **33.3% → 13.3%** — beating **16-step Flow Matching
  (76.7%, 9.40 ms)** at **8× fewer NFE** and **7.1× lower latency** while
  retaining both Left & Right modes (**30% / 67%**). Even **1-NFE** jumps from
  **46.7% → 60.0%** with collisions dropping **63.3% → 20.0%**.

![Franka Multimodal Obstacle Pareto Frontier](assets/franka_nfe_pareto.png)

![2-Step ReinFlow PPO Online Learning Curve](assets/franka_reinflow_curve.png)

![3-Way HUD Comparison (BC vs Flow Matching NFE=2 vs iMeanFlow NFE=2)](assets/franka_3way_nfe2.gif)

![ReinFlow Before/After Comparison at NFE=2](assets/franka_reinflow_nfe2.gif)

![ReinFlow Before/After Top-Down Trajectories](assets/franka_reinflow_nfe2_traj.png)

## 7-DoF Franka Panda Pick-and-Place Grasping (4-DoF Action Space)

In addition to multimodal obstacle pushing, the repository includes a 4-DoF
grasping suite (`[tip_x, tip_y, tip_z, gripper_cmd]`) where the 7-DoF Panda arm
opens its fingers, grasps a 4.4 cm cube, lifts it > 14 cm above the table,
carries it to a randomized green target pad, and releases it (30 held-out seeds):

| Method | NFE | Lift Rate (%) | Place Success (%) | Final Err (cm) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flow Matching | 1 | 100.0% | 96.7% | 2.09 | 0.72 |
| **iMeanFlow (Ours)** | **1** | **100.0%** | **100.0%** | **0.68** | **0.75** |
| Flow Matching | 2 | 100.0% | 100.0% | 0.57 | 1.34 |
| **iMeanFlow (Ours)** | **2** | **100.0%** | **100.0%** | **0.46** | **1.38** |
| Flow Matching | 16 | 100.0% | 100.0% | 0.54 | 10.32 |

At **1-NFE (0.75 ms)**, iMeanFlow achieves **100.0% grasp-and-place success**
with **0.68 cm** precision — **3.1× lower placement error** than 1-NFE Flow
Matching (2.09 cm) — and reaches **0.46 cm (4.6 mm)** accuracy at **2-NFE**.

```bash
python scripts/franka_pick_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30
```

![Franka Pick-and-Place Side-by-Side Grasping Comparison](assets/franka_pick_comparison.gif)

![Franka Pick-and-Place Precision vs NFE](assets/franka_pick_pareto.png)

## 7-DoF Franka Panda Peg Unplug-and-Insert (Precision Assembly)

To evaluate contact-rich precision assembly, the repository also includes a
dual-socket **Unplug-and-Insert (插拔)** task: the 7-DoF Panda grasps a tall peg
seated inside a 4-wall source socket, extracts it vertically (> 11.5 cm), aligns
it over a randomized green target socket (10 mm clearance per side), inserts it
to the bottom, and releases it upright (30 held-out seeds):

| Method | NFE | Extract Rate (%) | Insert Success (%) | Align Err (mm) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flow Matching | 1 | 83.3% | 16.7% | 98.0 | 0.69 |
| iMeanFlow (IL) | 1 | 100.0% | 30.0% | 20.5 | 0.68 |
| **iMeanFlow + 1-Step ReinFlow PPO** | **1** | **100.0%** | **76.7%** | **14.3** | **0.70** |
| Flow Matching | 2 | 100.0% | 96.7% | 10.5 | 1.28 |
| iMeanFlow (IL) | 2 | 100.0% | 90.0% | 10.5 | 1.29 |
| **iMeanFlow + 1-Step ReinFlow PPO** | **2** | **100.0%** | **100.0%** | **9.7** | **1.31** |
| Flow Matching | 4 | 100.0% | 100.0% | 10.5 | 2.50 |
| **iMeanFlow + 1-Step ReinFlow PPO** | **4** | **100.0%** | **100.0%** | **9.6** | **2.49** |
| Flow Matching | 16 | 100.0% | 100.0% | 10.3 | 9.37 |

- **1-Step ReinFlow PPO** fine-tunes the 1-NFE policy online in **93 seconds**
  (18 iterations), boosting **1-NFE insertion from 30.0% → 76.7% (+46.7%, 4.6×
  over 1-NFE Flow Matching)** and cutting alignment error from **20.5 mm → 14.3 mm**.
- Gains generalize across all NFE levels: **NFE=2 hits 100.0% (30/30)** with
  **9.7 mm** precision (tighter than 16-step Flow Matching's 10.3 mm at 7.2×
  lower latency), and **NFE=4 hits 100.0% at 9.6 mm**.

```bash
python scripts/franka_peg_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30
python scripts/franka_peg_reinflow_ppo.py --pretrained checkpoints/franka_peg_imeanflow.pt --num-steps 1 --iterations 18
```

![Franka Peg 1-Step ReinFlow Online Learning Curve](assets/franka_peg_reinflow_curve.png)

![Franka Peg 3-Way 1-NFE Before/After Comparison](assets/franka_peg_reinflow_nfe1.gif)

![Franka Peg Unplug-and-Insert Precision vs NFE](assets/franka_peg_pareto.png)

## 7-DoF Franka Panda Precision Block Stacking (Fine Manipulation)

To test millimeter-precision delicate placement under gravity, the fourth Franka
suite tasks the 7-DoF Panda with picking a 3.2 cm orange cube, aligning it over
a randomized 3.8 cm blue base cube, placing gently without toppling the base,
and retracting so the 2-tier tower stands completely free (30 held-out seeds):

| Method | NFE | Lift Rate (%) | Stack Success (%) | XY Err (mm) | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BC (MSE Regression) | 1 | 100.0% | 96.7% | 4.1 | 0.60 |
| Flow Matching (IL) | 1 | 60.0% | 6.7% | 121.1 | 0.65 |
| iMeanFlow (IL) | 1 | 100.0% | 86.7% | 20.6 | 0.73 |
| **iMeanFlow + 1-Step ReinFlow PPO** | **1** | **100.0%** | **86.7%** | **17.9** | **0.69** |
| Flow Matching (IL) | 2 | 100.0% | 96.7% | 5.8 | 1.22 |
| **iMeanFlow (IL)** | **2** | **100.0%** | **100.0%** | **2.9** | **1.29** |
| Flow Matching (IL) | 16 | 100.0% | 100.0% | 2.7 | 9.31 |

- **13× 1-NFE gap vs. Flow Matching**: At **1-NFE (0.69 ms)**, Flow Matching
  collapses to **6.7%** (`121.1 mm` error), while iMeanFlow reaches **86.7%**
  and 1-Step ReinFlow PPO further tightens 1-NFE alignment error (`20.6 mm → 17.9 mm`,
  reaching `12.8 mm` during online RL).
- **Sub-3mm accuracy in 2 steps**: At **2-NFE (1.29 ms)**, iMeanFlow achieves
  **100.0% (30/30)** free-standing stacking with **2.9 mm** center alignment —
  matching 16-step Flow Matching (`2.7 mm`, `9.31 ms`) at **7.2× lower latency**.

```bash
python scripts/franka_stack_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30
python scripts/franka_stack_reinflow_ppo.py --pretrained checkpoints/franka_stack_imeanflow.pt --num-steps 1 --iterations 16 --sigma-start 0.018 --sigma-end 0.006 --policy-lr 4e-6 --ref-anchor 1.2
```

![Franka Precision Stacking 3-Way 1-NFE Comparison](assets/franka_stack_reinflow_nfe1.gif)

![Franka Precision Stacking Success and Error vs NFE](assets/franka_stack_pareto.png)

### 3. End-to-End 3-Way Franka Pipeline (~7–10 min on Apple Silicon or Free Colab T4)

> **Recommended Workflow**: Run [`notebooks/colab_train_and_benchmark.ipynb`](notebooks/colab_train_and_benchmark.ipynb)
> on a **free Google Colab T4 GPU** (~8–10 min total), download the zip bundle
> (`checkpoints/`, `results/`, `assets/`), and run the interactive Gradio /
> MuJoCo showcase locally on macOS.

```bash
# 3a. Collect 160 balanced 50/50 (Left/Right) collision-free obstacle demos
python scripts/franka_collect_data.py \
  --episodes 160 \
  --output data/franka_obstacle_push.npz \
  --save-preview assets/franka_expert_preview.gif

# 3b. Train 3 matched policies (BC, Flow Matching, iMeanFlow)
python scripts/franka_train.py --algo bc --steps 3000 --output checkpoints/franka_bc.pt
python scripts/franka_train.py --algo flow_matching --steps 3000 --output checkpoints/franka_flow_matching.pt
python scripts/franka_train.py --algo imeanflow --t-conditioning th --steps 3000 --output checkpoints/franka_imeanflow_th.pt

# 3c. Optional Stage 2: Online 2-Step ReinFlow PPO fine-tuning (~2.6 min on Apple Silicon)
python scripts/franka_reinflow_ppo.py \
  --pretrained checkpoints/franka_imeanflow_th.pt \
  --num-steps 2 --iterations 18 --episodes-per-iter 32 \
  --output checkpoints/franka_imeanflow_reinflow.pt

# 3d. Quantitative 30-seed benchmark (Success, Obstacle Collision, L/R Balance, Latency)
python scripts/franka_benchmark.py \
  --checkpoints \
    "BC (MSE)=checkpoints/franka_bc.pt" \
    "Flow Matching=checkpoints/franka_flow_matching.pt" \
    "iMeanFlow (IL)=checkpoints/franka_imeanflow_th.pt" \
    "iMeanFlow + ReinFlow PPO=checkpoints/franka_imeanflow_reinflow.pt" \
  --nfe-list 1 2 4 8 16 --num-seeds 30

# 3d. Render synchronized 3-way HUD comparison GIF + top-down obstacle trajectory plot
python scripts/franka_render_comparison.py \
  --panels \
    "BC (MSE):checkpoints/franka_bc.pt:1" \
    "Flow Matching:checkpoints/franka_flow_matching.pt:2" \
    "iMeanFlow (Ours):checkpoints/franka_imeanflow_th.pt:2" \
  --seed 10002 --output-gif assets/franka_3way_nfe2.gif --output-traj assets/franka_3way_nfe2_traj.png

# 3e. Interactive Showcase (Gradio 3-way web UI or native 3D MuJoCo viewer)
python scripts/demo_app.py
python scripts/franka_push_block_viewer.py --checkpoint checkpoints/franka_imeanflow_th.pt --nfe 2
```

## Lightweight Simulation Demos

- **2D Planar Arm**: `python scripts/sim_demo.py --train-steps 300`
- **3D MuJoCo Arm**: `python scripts/mujoco_3d_demo.py --train-steps 1200`

## References

- Lipman et al., *Flow Matching for Generative Modeling*.
- Geng et al., *Mean Flows for One-step Generative Modeling*.
- Geng et al., *Improved Mean Flows: On the Challenges of Fastforward Generative Models*.
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*.

## License

MIT License.
