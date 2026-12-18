from __future__ import annotations

import re
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover - optional mujoco extra
    mujoco = None  # type: ignore[assignment]

from imeanflow_robotics.franka_env import (
    ARM_JOINTS,
    DEFAULT_HOME_Q,
    FINGER_JOINTS,
    HAND_TO_TIP_Z,
    RobotAddresses,
    _get_panda_xml_path,
    _orientation_error,
)

STACK_WORKSPACE_LOW = np.array([0.30, -0.28, 0.015], dtype=np.float64)
STACK_WORKSPACE_HIGH = np.array([0.70, 0.28, 0.280], dtype=np.float64)

BASE_HALF = 0.019
TOP_HALF = 0.016


@dataclass
class StackEpisodeTrace:
    obs: np.ndarray
    actions: np.ndarray
    ee_xyz: np.ndarray
    top_xyz: np.ndarray
    base_xyz: np.ndarray
    final_xy_error: float
    lifted: bool
    stacked: bool
    frames: list[np.ndarray] | None = None


def build_franka_stack_scene_xml(
    panda_xml_path: Path,
    top_xy: np.ndarray,
    base_xy: np.ndarray,
    table_top_z: float = 0.0,
) -> str:
    """Append a precision two-cube stacking scene to the official Menagerie Panda XML."""
    base_xml = panda_xml_path.read_text(encoding="utf-8")
    base_xml = re.sub(r"\n\s*<keyframe>.*?</keyframe>\s*", "\n", base_xml, flags=re.DOTALL)
    if "<visual>" not in base_xml:
        visual_block = (
            "\n  <visual>\n"
            '    <global offwidth="960" offheight="720"/>\n'
            '    <quality shadowsize="2048"/>\n'
            "  </visual>\n"
        )
        base_xml = base_xml.replace("<worldbody>", visual_block + "  <worldbody>", 1)

    table_half_z = 0.025
    scene = f"""
    <camera name="demo" pos="1.02 -0.82 0.62" xyaxes="0.632 0.775 0 -0.375 0.306 0.875"/>
    <camera name="top" pos="0.50 0.0 0.90" xyaxes="0 1 0 -1 0 0"/>
    <light name="stack_key_light" pos="0.5 -0.6 1.4" dir="0 0.3 -1" diffuse="0.85 0.85 0.85"/>
    <light name="stack_fill_light" pos="0.4 0.8 1.2" dir="0 -0.4 -1" diffuse="0.35 0.35 0.40"/>
    <geom name="floor" type="plane" pos="0 0 {table_top_z - 2 * table_half_z:.4f}"
          size="3 3 0.05" rgba="0.93 0.94 0.96 1"/>
    <geom name="table" type="box" pos="0.50 0 {table_top_z - table_half_z:.4f}"
          size="0.44 0.40 {table_half_z:.4f}" rgba="0.85 0.83 0.78 1"
          friction="1.2 0.02 0.0001"/>
    <body name="base_cube" pos="{base_xy[0]:.4f} {base_xy[1]:.4f} {table_top_z + BASE_HALF:.4f}">
      <freejoint name="base_free"/>
      <geom name="base_geom" type="box" size="{BASE_HALF:.4f} {BASE_HALF:.4f} {BASE_HALF:.4f}"
            mass="0.14" rgba="0.16 0.45 0.88 1"
            friction="1.6 0.04 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    </body>
    <body name="top_cube" pos="{top_xy[0]:.4f} {top_xy[1]:.4f} {table_top_z + TOP_HALF:.4f}">
      <freejoint name="top_free"/>
      <geom name="top_geom" type="box" size="{TOP_HALF:.4f} {TOP_HALF:.4f} {TOP_HALF:.4f}"
            mass="0.05" rgba="0.96 0.42 0.14 1"
            friction="1.8 0.05 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    </body>
    """
    return base_xml.replace("<worldbody>", "<worldbody>\n" + textwrap.dedent(scene), 1)


def _load_stack_model(scene_xml: str, panda_xml_path: Path):
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_imeanflow_panda_stack.xml",
        dir=panda_xml_path.parent,
        encoding="utf-8",
        delete=False,
    ) as temp:
        temp.write(scene_xml)
        temp_path = Path(temp.name)
    try:
        model = mujoco.MjModel.from_xml_path(str(temp_path))
    finally:
        temp_path.unlink(missing_ok=True)
    return model


class FrankaStackEnv:
    """7-DoF Franka Panda MuJoCo Precision Block Stacking (精细叠放) environment.

    The robot must delicately grasp a small 3.2 cm orange cube, lift it, align
    within millimeter accuracy over a randomized 3.8 cm blue base cube, place it
    gently without toppling the base, release, and retract so the 2-tier tower
    stands free under gravity.

    Observation (17-dim):
        `[qpos_arm (7), gripper_open_frac (1), tip_xyz (3), top_cube_xyz (3), base_cube_xyz (3)]`

    Action (4-dim):
        `[tip_x, tip_y, tip_z, gripper_cmd]` (`0 = closed`, `1 = open`).
    """

    obs_dim = 17
    action_dim = 4

    def __init__(
        self,
        *,
        table_top_z: float = 0.0,
        substeps: int = 16,
        stack_xy_tol: float = 0.018,
        lift_z_threshold: float = 0.085,
        render_width: int = 640,
        render_height: int = 480,
    ):
        panda_xml_path = _get_panda_xml_path()
        self.table_top_z = float(table_top_z)
        self.substeps = int(substeps)
        self.stack_xy_tol = float(stack_xy_tol)
        self.lift_z_threshold = float(lift_z_threshold)
        self.render_width = int(render_width)
        self.render_height = int(render_height)

        init_top = np.array([0.46, -0.09], dtype=np.float64)
        init_base = np.array([0.52, 0.09], dtype=np.float64)
        scene_xml = build_franka_stack_scene_xml(
            panda_xml_path,
            top_xy=init_top,
            base_xy=init_base,
            table_top_z=self.table_top_z,
        )
        self.model = _load_stack_model(scene_xml, panda_xml_path)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self._renderer: Any = None

        self.addresses = self._build_addresses()
        self.base_qpos_adr = int(self.model.joint("base_free").qposadr[0])
        self.top_qpos_adr = int(self.model.joint("top_free").qposadr[0])
        self.top_dof_adr = int(self.model.joint("top_free").dofadr[0])
        self.hand_id = int(self.model.body("hand").id)
        self.base_id = int(self.model.body("base_cube").id)
        self.top_id = int(self.model.body("top_cube").id)

        self.home_q = DEFAULT_HOME_Q.copy()
        self.target_rot = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
        self.joint_target = self.home_q.copy()
        self.max_top_z = 0.0
        self.reset(top_xy=init_top, base_xy=init_base)

    def _build_addresses(self) -> RobotAddresses:
        jnt_ids = np.asarray([int(self.model.joint(n).id) for n in ARM_JOINTS], dtype=np.int64)
        qpos = np.asarray([int(self.model.joint(n).qposadr[0]) for n in ARM_JOINTS], dtype=np.int64)
        dof = np.asarray([int(self.model.joint(n).dofadr[0]) for n in ARM_JOINTS], dtype=np.int64)
        ctrl = np.asarray(
            [int(self.model.actuator(name=f"actuator{i}").id) for i in range(1, 8)], dtype=np.int64
        )
        q_low = self.model.jnt_range[jnt_ids, 0].copy()
        q_high = self.model.jnt_range[jnt_ids, 1].copy()
        finger_qpos = np.asarray(
            [int(self.model.joint(n).qposadr[0]) for n in FINGER_JOINTS], dtype=np.int64
        )
        gripper_ctrl_id = int(self.model.actuator("actuator8").id)
        top_qpos_adr = int(self.model.joint("top_free").qposadr[0])
        top_dof_adr = int(self.model.joint("top_free").dofadr[0])
        return RobotAddresses(
            jnt_ids=jnt_ids,
            qpos=qpos,
            dof=dof,
            ctrl=ctrl,
            q_low=q_low,
            q_high=q_high,
            finger_qpos=finger_qpos,
            gripper_ctrl_id=gripper_ctrl_id,
            block_qpos_adr=top_qpos_adr,
            block_dof_adr=top_dof_adr,
        )

    @staticmethod
    def sample_task(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(100):
            top_xy = np.array(
                [rng.uniform(0.42, 0.55), rng.uniform(-0.14, 0.14)], dtype=np.float64
            )
            base_xy = np.array(
                [rng.uniform(0.42, 0.56), rng.uniform(-0.14, 0.14)], dtype=np.float64
            )
            dist = float(np.linalg.norm(base_xy - top_xy))
            if 0.12 <= dist <= 0.24:
                return top_xy, base_xy
        return np.array([0.46, -0.09], dtype=np.float64), np.array([0.52, 0.09], dtype=np.float64)

    def get_tip_xyz(self, data: Any | None = None) -> np.ndarray:
        d = self.data if data is None else data
        hand_pos = d.xpos[self.hand_id]
        hand_rot = d.xmat[self.hand_id].reshape(3, 3)
        return (hand_pos + hand_rot[:, 2] * HAND_TO_TIP_Z).copy()

    def get_top_xyz(self) -> np.ndarray:
        return self.data.xpos[self.top_id].copy()

    def get_base_xyz(self) -> np.ndarray:
        return self.data.xpos[self.base_id].copy()

    def get_gripper_open_frac(self) -> float:
        return float(np.mean(self.data.qpos[self.addresses.finger_qpos]) / 0.04)

    def get_obs(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.qpos[self.addresses.qpos].copy(),
                np.array([self.get_gripper_open_frac()], dtype=np.float64),
                self.get_tip_xyz(),
                self.get_top_xyz(),
                self.get_base_xyz(),
            ]
        ).astype(np.float32)

    def stack_xy_error(self) -> float:
        return float(np.linalg.norm(self.get_top_xyz()[:2] - self.get_base_xyz()[:2]))

    def was_lifted(self) -> bool:
        return self.max_top_z >= self.table_top_z + self.lift_z_threshold

    def is_stacked(self) -> bool:
        top = self.get_top_xyz()
        base = self.get_base_xyz()
        tip = self.get_tip_xyz()
        top_vz = abs(float(self.data.qvel[self.top_dof_adr + 2]))

        expected_top_z = self.table_top_z + 2.0 * BASE_HALF + TOP_HALF  # 0.054 m
        on_top = (expected_top_z - 0.009) <= top[2] <= (expected_top_z + 0.010)
        base_flat = base[2] <= (self.table_top_z + BASE_HALF + 0.008)
        aligned = self.stack_xy_error() <= self.stack_xy_tol
        released = tip[2] >= 0.105 and self.get_gripper_open_frac() >= 0.55
        settled = top_vz < 0.08
        return self.was_lifted() and on_top and base_flat and aligned and released and settled

    def reset(
        self,
        *,
        seed: int | None = None,
        top_xy: np.ndarray | None = None,
        base_xy: np.ndarray | None = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        sampled_top, sampled_base = self.sample_task(rng)
        top_xy = sampled_top if top_xy is None else np.asarray(top_xy, dtype=np.float64)
        base_xy = sampled_base if base_xy is None else np.asarray(base_xy, dtype=np.float64)

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        self.data.qpos[self.addresses.qpos] = self.home_q
        self.data.qpos[self.addresses.finger_qpos] = 0.04

        self.data.qpos[self.base_qpos_adr : self.base_qpos_adr + 7] = [
            base_xy[0],
            base_xy[1],
            self.table_top_z + BASE_HALF,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.qpos[self.top_qpos_adr : self.top_qpos_adr + 7] = [
            top_xy[0],
            top_xy[1],
            self.table_top_z + TOP_HALF,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.ctrl[self.addresses.ctrl] = self.home_q
        self.data.ctrl[self.addresses.gripper_ctrl_id] = 255.0
        self.joint_target = self.home_q.copy()
        self.max_top_z = float(self.table_top_z + TOP_HALF)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def _ik_step(self, tip_target_xyz: np.ndarray, gripper_cmd: float) -> float:
        tip_target = np.clip(tip_target_xyz, STACK_WORKSPACE_LOW, STACK_WORKSPACE_HIGH)
        self.ik_data.qpos[:] = self.data.qpos
        self.ik_data.qvel[:] = 0.0
        self.ik_data.qpos[self.addresses.qpos] = self.joint_target
        mujoco.mj_forward(self.model, self.ik_data)

        tip_pos = self.get_tip_xyz(self.ik_data)
        hand_rot = self.ik_data.xmat[self.hand_id].reshape(3, 3)

        pos_err = tip_target - tip_pos
        rot_err = _orientation_error(hand_rot, self.target_rot)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, self.ik_data, jacp, jacr, tip_pos, self.hand_id)

        Jp = jacp[:, self.addresses.dof]
        Jr = jacr[:, self.addresses.dof]
        J = np.vstack([Jp, 0.45 * Jr])
        err = np.concatenate([0.65 * pos_err, 0.25 * rot_err])

        damping = 0.015
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        J_pinv = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), np.eye(6))
        null_proj = np.eye(7) - J_pinv @ J
        dq_posture = null_proj @ (0.04 * (self.home_q - self.joint_target))

        q_next = self.joint_target + np.clip(dq + dq_posture, -0.045, 0.045)
        q_next = np.clip(q_next, self.addresses.q_low, self.addresses.q_high)
        self.joint_target = q_next
        self.data.ctrl[self.addresses.ctrl] = q_next
        self.data.ctrl[self.addresses.gripper_ctrl_id] = float(np.clip(gripper_cmd, 0.0, 1.0)) * 255.0
        return float(np.linalg.norm(pos_err))

    def step(self, action: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64)
        tip_target = np.clip(act[:3], STACK_WORKSPACE_LOW, STACK_WORKSPACE_HIGH)
        grip_cmd = float(np.clip(act[3], 0.0, 1.0))
        ik_err = 0.0
        for _ in range(self.substeps):
            ik_err = self._ik_step(tip_target, grip_cmd)
            mujoco.mj_step(self.model, self.data)
            self.max_top_z = max(self.max_top_z, float(self.data.xpos[self.top_id][2]))
        info = {
            "ik_error": ik_err,
            "stack_xy_error": self.stack_xy_error(),
            "top_xyz": self.get_top_xyz(),
            "base_xyz": self.get_base_xyz(),
            "lifted": self.was_lifted(),
            "stacked": self.is_stacked(),
            "tip_xyz": self.get_tip_xyz(),
        }
        return self.get_obs(), info

    def render(self, camera: str = "demo") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        camera_id = int(self.model.camera(camera).id)
        self._renderer.update_scene(self.data, camera=camera_id)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class FrankaStackExpert:
    """7-phase closed-loop expert for precision free-standing block stacking."""

    def __init__(
        self,
        *,
        hover_z: float = 0.145,
        grasp_z: float = 0.017,
        stack_z: float = 0.058,
        max_step: float = 0.017,
    ):
        self.hover_z = float(hover_z)
        self.grasp_z = float(grasp_z)
        self.stack_z = float(stack_z)
        self.max_step = float(max_step)
        self.phase = "approach"
        self.hold_count = 0
        self._cmd_xyz: np.ndarray | None = None

    def reset(self, tip_xyz: np.ndarray) -> None:
        self.phase = "approach"
        self.hold_count = 0
        self._cmd_xyz = np.clip(tip_xyz.astype(np.float64), STACK_WORKSPACE_LOW, STACK_WORKSPACE_HIGH)

    def act(self, obs: np.ndarray) -> np.ndarray:
        tip_xyz = obs[8:11].astype(np.float64)
        top_xyz = obs[11:14].astype(np.float64)
        base_xyz = obs[14:17].astype(np.float64)
        if self._cmd_xyz is None:
            self._cmd_xyz = np.clip(tip_xyz.copy(), STACK_WORKSPACE_LOW, STACK_WORKSPACE_HIGH)

        grip_cmd = 1.0
        step_limit = self.max_step
        if self.phase == "approach":
            goal = np.array([top_xyz[0], top_xyz[1], self.hover_z], dtype=np.float64)
            grip_cmd = 1.0
            if float(np.linalg.norm(tip_xyz[:2] - top_xyz[:2])) < 0.012 and tip_xyz[2] > 0.115:
                self.phase = "descend"
        elif self.phase == "descend":
            goal = np.array([top_xyz[0], top_xyz[1], self.grasp_z], dtype=np.float64)
            grip_cmd = 1.0
            if (
                abs(tip_xyz[2] - self.grasp_z) < 0.008
                and float(np.linalg.norm(tip_xyz[:2] - top_xyz[:2])) < 0.012
            ):
                self.phase = "close"
                self.hold_count = 0
        elif self.phase == "close":
            goal = np.array([top_xyz[0], top_xyz[1], self.grasp_z], dtype=np.float64)
            grip_cmd = 0.0
            self.hold_count += 1
            if self.hold_count >= 10:
                self.phase = "lift"
        elif self.phase == "lift":
            goal = np.array([top_xyz[0], top_xyz[1], self.hover_z], dtype=np.float64)
            grip_cmd = 0.0
            if tip_xyz[2] > 0.125:
                self.phase = "align"
        elif self.phase == "align":
            goal = np.array([base_xyz[0], base_xyz[1], self.hover_z], dtype=np.float64)
            grip_cmd = 0.0
            if float(np.linalg.norm(tip_xyz[:2] - base_xyz[:2])) < 0.006:
                self.phase = "lower"
        elif self.phase == "lower":
            step_limit = 0.011
            goal = np.array([base_xyz[0], base_xyz[1], self.stack_z], dtype=np.float64)
            grip_cmd = 0.0
            if abs(tip_xyz[2] - self.stack_z) < 0.008:
                self.phase = "release"
                self.hold_count = 0
        elif self.phase == "release":
            goal = np.array([base_xyz[0], base_xyz[1], self.stack_z + 0.004], dtype=np.float64)
            grip_cmd = 1.0
            self.hold_count += 1
            if self.hold_count >= 6:
                self.phase = "retract"
        else:
            goal = np.array([base_xyz[0], base_xyz[1], 0.150], dtype=np.float64)
            grip_cmd = 1.0

        delta = goal - self._cmd_xyz
        norm = float(np.linalg.norm(delta))
        if norm > step_limit:
            delta = delta * (step_limit / norm)
        self._cmd_xyz = np.clip(self._cmd_xyz + delta, STACK_WORKSPACE_LOW, STACK_WORKSPACE_HIGH)
        return np.array(
            [self._cmd_xyz[0], self._cmd_xyz[1], self._cmd_xyz[2], grip_cmd], dtype=np.float32
        )


def rollout_franka_stack_expert(
    env: FrankaStackEnv,
    *,
    seed: int,
    max_steps: int = 125,
    render: bool = False,
    camera: str = "demo",
) -> StackEpisodeTrace:
    obs = env.reset(seed=seed)
    expert = FrankaStackExpert()
    expert.reset(env.get_tip_xyz())

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ee_list: list[np.ndarray] = []
    top_list: list[np.ndarray] = []
    base_list: list[np.ndarray] = []
    frames: list[np.ndarray] | None = [] if render else None

    for _ in range(max_steps):
        action = expert.act(obs)
        obs_list.append(obs.copy())
        act_list.append(action.copy())
        ee_list.append(env.get_tip_xyz())
        top_list.append(env.get_top_xyz())
        base_list.append(env.get_base_xyz())
        if frames is not None:
            frames.append(env.render(camera=camera))
        obs, _ = env.step(action)
        if expert.phase == "retract" and env.is_stacked() and env.get_tip_xyz()[2] > 0.130:
            for _ in range(6):
                hold_act = expert.act(obs)
                obs_list.append(obs.copy())
                act_list.append(hold_act.copy())
                ee_list.append(env.get_tip_xyz())
                top_list.append(env.get_top_xyz())
                base_list.append(env.get_base_xyz())
                if frames is not None:
                    frames.append(env.render(camera=camera))
                obs, _ = env.step(hold_act)
            break

    return StackEpisodeTrace(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(act_list, dtype=np.float32),
        ee_xyz=np.asarray(ee_list, dtype=np.float32),
        top_xyz=np.asarray(top_list, dtype=np.float32),
        base_xyz=np.asarray(base_list, dtype=np.float32),
        final_xy_error=env.stack_xy_error(),
        lifted=env.was_lifted(),
        stacked=env.is_stacked(),
        frames=frames,
    )
