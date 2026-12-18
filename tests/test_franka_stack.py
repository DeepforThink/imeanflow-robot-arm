import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robot_descriptions")

from imeanflow_robotics.franka_stack_env import FrankaStackEnv, rollout_franka_stack_expert


def test_franka_precision_stack_expert_builds_freestanding_tower():
    env = FrankaStackEnv()
    try:
        trace = rollout_franka_stack_expert(env, seed=0, max_steps=125, render=False)
        assert trace.obs.shape[1] == env.obs_dim
        assert trace.actions.shape[1] == env.action_dim
        assert trace.lifted
        assert trace.stacked
        assert trace.final_xy_error < 0.015
    finally:
        env.close()
