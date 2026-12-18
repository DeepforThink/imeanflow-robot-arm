import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("robot_descriptions")

from imeanflow_robotics.franka_env import ARM_JOINTS, FrankaPushBlockEnv, rollout_franka_expert


def test_franka_joint_range_indexing_regression():
    """Ensure joint limits correspond to Panda's joint1..joint7, not block_free."""
    env = FrankaPushBlockEnv(with_obstacle=True)
    try:
        for i, name in enumerate(ARM_JOINTS):
            jnt_id = int(env.model.joint(name).id)
            assert env.addresses.jnt_ids[i] == jnt_id
            assert np.isclose(env.addresses.q_low[i], env.model.jnt_range[jnt_id, 0])
            assert np.isclose(env.addresses.q_high[i], env.model.jnt_range[jnt_id, 1])
            assert env.addresses.q_high[i] - env.addresses.q_low[i] > 1.0
    finally:
        env.close()


def test_franka_multimodal_obstacle_expert_left_and_right():
    """Verify both Left (+1) and Right (-1) obstacle-detour modes succeed cleanly."""
    env = FrankaPushBlockEnv(with_obstacle=True)
    try:
        left_trace = rollout_franka_expert(env, seed=0, side=1, max_steps=180, render=False)
        right_trace = rollout_franka_expert(env, seed=7, side=-1, max_steps=180, render=False)
        assert left_trace.obs.shape[1] == env.obs_dim
        assert left_trace.actions.shape[1] == env.action_dim
        assert left_trace.success and not left_trace.hit_obstacle
        assert left_trace.mode_side == 1
        assert right_trace.success and not right_trace.hit_obstacle
        assert right_trace.mode_side == -1
    finally:
        env.close()
