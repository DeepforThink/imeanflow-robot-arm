.PHONY: install install-mujoco install-demo test lint nfe-ablation franka-collect franka-train franka-bench franka-compare franka-viewer demo-app

install:
	pip install -e ".[dev]"

install-mujoco:
	pip install -e ".[dev,mujoco]"

install-demo:
	pip install -e ".[dev,demo]"

test:
	pytest -q

lint:
	ruff check src scripts tests

nfe-ablation:
	python scripts/nfe_benchmark.py --steps 800

franka-collect:
	python scripts/franka_collect_data.py --episodes 160 --save-preview assets/franka_expert_preview.gif

franka-train:
	python scripts/franka_train.py --algo bc --steps 3000
	python scripts/franka_train.py --algo flow_matching --steps 3000
	python scripts/franka_train.py --algo imeanflow --t-conditioning th --steps 3000

franka-reinflow:
	python scripts/franka_reinflow_ppo.py --pretrained checkpoints/franka_imeanflow_th.pt --num-steps 2 --iterations 18

franka-pick:
	python scripts/franka_pick_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30

franka-peg:
	python scripts/franka_peg_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30

franka-peg-reinflow:
	python scripts/franka_peg_reinflow_ppo.py --pretrained checkpoints/franka_peg_imeanflow.pt --num-steps 1 --iterations 18

franka-stack:
	python scripts/franka_stack_pipeline.py --episodes 120 --train-steps 2500 --eval-seeds 30

franka-stack-reinflow:
	python scripts/franka_stack_reinflow_ppo.py --pretrained checkpoints/franka_stack_imeanflow.pt --num-steps 1 --iterations 16 --sigma-start 0.018 --sigma-end 0.006 --policy-lr 4e-6 --ref-anchor 1.2

franka-bench:
	python scripts/franka_benchmark.py \
		--checkpoints \
			"BC (MSE)=checkpoints/franka_bc.pt" \
			"Flow Matching=checkpoints/franka_flow_matching.pt" \
			"iMeanFlow (IL)=checkpoints/franka_imeanflow_th.pt" \
			"iMeanFlow + ReinFlow PPO=checkpoints/franka_imeanflow_reinflow.pt" \
		--nfe-list 1 2 4 8 16 --num-seeds 30

franka-compare:
	python scripts/franka_render_comparison.py \
		--panels \
			"BC (MSE):checkpoints/franka_bc.pt:1" \
			"Flow Matching:checkpoints/franka_flow_matching.pt:2" \
			"iMeanFlow (Ours):checkpoints/franka_imeanflow_th.pt:2" \
		--output-gif assets/franka_3way_nfe2.gif \
		--output-traj assets/franka_3way_nfe2_traj.png

franka-viewer:
	python scripts/franka_push_block_viewer.py

demo-app:
	python scripts/demo_app.py
