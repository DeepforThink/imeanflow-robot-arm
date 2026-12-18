import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robot_descriptions")

from imeanflow_robotics.franka_pick_env import FrankaPickPlaceEnv, rollout_franka_pick_expert


def test_franka_pick_place_expert_lifts_and_places():
    env = FrankaPickPlaceEnv()
    try:
        trace = rollout_franka_pick_expert(env, seed=0, max_steps=120, render=False)
        assert trace.obs.shape[1] == env.obs_dim
        assert trace.actions.shape[1] == env.action_dim
        assert trace.lifted
        assert trace.success
        assert trace.final_error < 0.04
    finally:
        env.close()
