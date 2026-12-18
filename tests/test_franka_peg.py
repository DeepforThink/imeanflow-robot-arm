import pytest

pytest.importorskip("mujoco")
pytest.importorskip("robot_descriptions")

from imeanflow_robotics.franka_peg_env import FrankaPegInsertEnv, rollout_franka_peg_expert


def test_franka_peg_unplug_and_insert_expert():
    env = FrankaPegInsertEnv()
    try:
        trace = rollout_franka_peg_expert(env, seed=0, max_steps=135, render=False)
        assert trace.obs.shape[1] == env.obs_dim
        assert trace.actions.shape[1] == env.action_dim
        assert trace.extracted
        assert trace.inserted
        assert trace.final_error < 0.016
    finally:
        env.close()
