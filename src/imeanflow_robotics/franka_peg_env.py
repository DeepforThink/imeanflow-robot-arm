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

PEG_WORKSPACE_LOW = np.array([0.30, -0.28, 0.045], dtype=np.float64)
PEG_WORKSPACE_HIGH = np.array([0.70, 0.28, 0.280], dtype=np.float64)

PEG_HALF_XY = 0.015
PEG_HALF_Z = 0.042
SOCKET_INNER_HALF = 0.025
SOCKET_WALL_THICK = 0.012
SOCKET_WALL_HEIGHT = 0.036


@dataclass
class PegEpisodeTrace:
    obs: np.ndarray
    actions: np.ndarray
    ee_xyz: np.ndarray
    peg_xyz: np.ndarray
    start_socket_xy: np.ndarray
    target_socket_xy: np.ndarray
    max_peg_z: float
    final_error: float
    extracted: bool
    inserted: bool
    frames: list[np.ndarray] | None = None


def _socket_walls_xml(prefix: str, cx: float, cy: float, table_top_z: float, rgba: str) -> str:
    """Build 4 solid collision walls forming a square physical socket cavity."""
    ih = SOCKET_INNER_HALF
    wt = SOCKET_WALL_THICK
    wh = SOCKET_WALL_HEIGHT
    outer = ih + wt
    hz = wh * 0.5
    zc = table_top_z + hz
    offset = ih + wt * 0.5
    return f"""
    <body name="{prefix}_socket" pos="{cx:.4f} {cy:.4f} 0">
      <geom name="{prefix}_w_px" type="box" pos="{offset:.4f} 0 {zc:.4f}"
            size="{wt * 0.5:.4f} {outer:.4f} {hz:.4f}" rgba="{rgba}"
            friction="0.25 0.005 0.0001"/>
      <geom name="{prefix}_w_nx" type="box" pos="{-offset:.4f} 0 {zc:.4f}"
            size="{wt * 0.5:.4f} {outer:.4f} {hz:.4f}" rgba="{rgba}"
            friction="0.25 0.005 0.0001"/>
      <geom name="{prefix}_w_py" type="box" pos="0 {offset:.4f} {zc:.4f}"
            size="{ih:.4f} {wt * 0.5:.4f} {hz:.4f}" rgba="{rgba}"
            friction="0.25 0.005 0.0001"/>
      <geom name="{prefix}_w_ny" type="box" pos="0 {-offset:.4f} {zc:.4f}"
            size="{ih:.4f} {wt * 0.5:.4f} {hz:.4f}" rgba="{rgba}"
            friction="0.25 0.005 0.0001"/>
      <geom name="{prefix}_pad" type="box" pos="0 0 {table_top_z + 0.001:.4f}"
            size="{ih:.4f} {ih:.4f} 0.001" rgba="{rgba}" contype="0" conaffinity="0"/>
    </body>
    """


def build_franka_peg_scene_xml(
    panda_xml_path: Path,
    start_xy: np.ndarray,
    target_xy: np.ndarray,
    table_top_z: float = 0.0,
) -> str:
    """Append a dual-socket peg unplug-and-reinsert scene to official Menagerie Panda XML."""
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
    src_socket_xml = _socket_walls_xml(
        "src", float(start_xy[0]), float(start_xy[1]), table_top_z, "0.42 0.46 0.52 1"
    )
    dst_socket_xml = _socket_walls_xml(
        "dst", float(target_xy[0]), float(target_xy[1]), table_top_z, "0.14 0.68 0.40 1"
    )
    scene = f"""
    <camera name="demo" pos="1.04 -0.84 0.66" xyaxes="0.632 0.775 0 -0.375 0.306 0.875"/>
    <camera name="top" pos="0.50 0.0 0.92" xyaxes="0 1 0 -1 0 0"/>
    <light name="peg_key_light" pos="0.5 -0.6 1.4" dir="0 0.3 -1" diffuse="0.85 0.85 0.85"/>
    <light name="peg_fill_light" pos="0.4 0.8 1.2" dir="0 -0.4 -1" diffuse="0.35 0.35 0.40"/>
    <geom name="floor" type="plane" pos="0 0 {table_top_z - 2 * table_half_z:.4f}"
          size="3 3 0.05" rgba="0.93 0.94 0.96 1"/>
    <geom name="table" type="box" pos="0.50 0 {table_top_z - table_half_z:.4f}"
          size="0.44 0.40 {table_half_z:.4f}" rgba="0.85 0.83 0.78 1"
          friction="1.0 0.02 0.0001"/>
    {src_socket_xml}
    {dst_socket_xml}
    <body name="peg" pos="{start_xy[0]:.4f} {start_xy[1]:.4f} {table_top_z + PEG_HALF_Z:.4f}">
      <freejoint name="peg_free"/>
      <geom name="peg_geom" type="box" size="{PEG_HALF_XY:.4f} {PEG_HALF_XY:.4f} {PEG_HALF_Z:.4f}"
            mass="0.06" rgba="0.96 0.68 0.10 1"
            friction="1.8 0.05 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    </body>
    """
    return base_xml.replace("<worldbody>", "<worldbody>\n" + textwrap.dedent(scene), 1)


def _load_peg_model(scene_xml: str, panda_xml_path: Path):
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_imeanflow_panda_peg.xml",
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


class FrankaPegInsertEnv:
    """7-DoF Franka Panda MuJoCo Peg Unplug-and-Insert (插拔) environment.

    A tall rectangular peg starts seated upright inside a physical 4-wall source
    socket. The robot must grasp the peg, extract it vertically out of the source
    socket, align it over a randomized green target socket (10 mm clearance per
    side), insert it vertically to the bottom, and release it upright.

    Observation (18-dim):
        `[qpos_arm (7), gripper_open_frac (1), tip_xyz (3), peg_xyz (3),
          start_socket_xy (2), target_socket_xy (2)]`

    Action (4-dim):
        `[tip_x, tip_y, tip_z, gripper_cmd]` (`0 = closed`, `1 = open`).
    """

    obs_dim = 18
    action_dim = 4

    def __init__(
        self,
        *,
        table_top_z: float = 0.0,
        substeps: int = 16,
        insert_xy_tol: float = 0.016,
        extract_z_threshold: float = 0.115,
        render_width: int = 640,
        render_height: int = 480,
    ):
        panda_xml_path = _get_panda_xml_path()
        self.table_top_z = float(table_top_z)
        self.substeps = int(substeps)
        self.insert_xy_tol = float(insert_xy_tol)
        self.extract_z_threshold = float(extract_z_threshold)
        self.render_width = int(render_width)
        self.render_height = int(render_height)

        init_src = np.array([0.46, -0.09], dtype=np.float64)
        init_dst = np.array([0.52, 0.09], dtype=np.float64)
        scene_xml = build_franka_peg_scene_xml(
            panda_xml_path,
            start_xy=init_src,
            target_xy=init_dst,
            table_top_z=self.table_top_z,
        )
        self.model = _load_peg_model(scene_xml, panda_xml_path)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self._renderer: Any = None

        self.addresses = self._build_addresses()
        self.hand_id = int(self.model.body("hand").id)
        self.peg_id = int(self.model.body("peg").id)
        self.src_socket_id = int(self.model.body("src_socket").id)
        self.dst_socket_id = int(self.model.body("dst_socket").id)

        self.home_q = DEFAULT_HOME_Q.copy()
        self.target_rot = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
        self.start_socket_xy = init_src.copy()
        self.target_socket_xy = init_dst.copy()
        self.joint_target = self.home_q.copy()
        self.max_peg_z = 0.0
        self.reset(start_xy=init_src, target_xy=init_dst)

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
        peg_qpos_adr = int(self.model.joint("peg_free").qposadr[0])
        peg_dof_adr = int(self.model.joint("peg_free").dofadr[0])
        return RobotAddresses(
            jnt_ids=jnt_ids,
            qpos=qpos,
            dof=dof,
            ctrl=ctrl,
            q_low=q_low,
            q_high=q_high,
            finger_qpos=finger_qpos,
            gripper_ctrl_id=gripper_ctrl_id,
            block_qpos_adr=peg_qpos_adr,
            block_dof_adr=peg_dof_adr,
        )

    @staticmethod
    def sample_task(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(100):
            src_xy = np.array(
                [rng.uniform(0.42, 0.54), rng.uniform(-0.14, 0.14)], dtype=np.float64
            )
            dst_xy = np.array(
                [rng.uniform(0.42, 0.56), rng.uniform(-0.14, 0.14)], dtype=np.float64
            )
            dist = float(np.linalg.norm(dst_xy - src_xy))
            if 0.14 <= dist <= 0.25:
                return src_xy, dst_xy
        return np.array([0.46, -0.09], dtype=np.float64), np.array([0.52, 0.09], dtype=np.float64)

    def get_tip_xyz(self, data: Any | None = None) -> np.ndarray:
        d = self.data if data is None else data
        hand_pos = d.xpos[self.hand_id]
        hand_rot = d.xmat[self.hand_id].reshape(3, 3)
        return (hand_pos + hand_rot[:, 2] * HAND_TO_TIP_Z).copy()

    def get_peg_xyz(self) -> np.ndarray:
        return self.data.xpos[self.peg_id].copy()

    def get_peg_upright_cos(self) -> float:
        rot = self.data.xmat[self.peg_id].reshape(3, 3)
        return float(abs(rot[2, 2]))

    def get_gripper_open_frac(self) -> float:
        return float(np.mean(self.data.qpos[self.addresses.finger_qpos]) / 0.04)

    def get_obs(self) -> np.ndarray:
        return np.concatenate(
            [
                self.data.qpos[self.addresses.qpos].copy(),
                np.array([self.get_gripper_open_frac()], dtype=np.float64),
                self.get_tip_xyz(),
                self.get_peg_xyz(),
                self.start_socket_xy.copy(),
                self.target_socket_xy.copy(),
            ]
        ).astype(np.float32)

    def peg_error(self) -> float:
        return float(np.linalg.norm(self.get_peg_xyz()[:2] - self.target_socket_xy))

    def was_extracted(self) -> bool:
        return self.max_peg_z >= self.table_top_z + self.extract_z_threshold

    def is_inserted(self) -> bool:
        peg = self.get_peg_xyz()
        seated = peg[2] <= (self.table_top_z + PEG_HALF_Z + 0.014)
        upright = self.get_peg_upright_cos() >= 0.92
        aligned = self.peg_error() <= self.insert_xy_tol
        return self.was_extracted() and seated and upright and aligned

    def reset(
        self,
        *,
        seed: int | None = None,
        start_xy: np.ndarray | None = None,
        target_xy: np.ndarray | None = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        sampled_src, sampled_dst = self.sample_task(rng)
        start_xy = sampled_src if start_xy is None else np.asarray(start_xy, dtype=np.float64)
        target_xy = sampled_dst if target_xy is None else np.asarray(target_xy, dtype=np.float64)

        self.start_socket_xy = start_xy.copy()
        self.target_socket_xy = target_xy.copy()
        self.model.body_pos[self.src_socket_id, :2] = self.start_socket_xy
        self.model.body_pos[self.dst_socket_id, :2] = self.target_socket_xy

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        self.data.qpos[self.addresses.qpos] = self.home_q
        self.data.qpos[self.addresses.finger_qpos] = 0.04

        adr = self.addresses.block_qpos_adr
        self.data.qpos[adr : adr + 7] = [
            start_xy[0],
            start_xy[1],
            self.table_top_z + PEG_HALF_Z,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.ctrl[self.addresses.ctrl] = self.home_q
        self.data.ctrl[self.addresses.gripper_ctrl_id] = 255.0
        self.joint_target = self.home_q.copy()
        self.max_peg_z = float(self.table_top_z + PEG_HALF_Z)
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def _ik_step(self, tip_target_xyz: np.ndarray, gripper_cmd: float) -> float:
        tip_target = np.clip(tip_target_xyz, PEG_WORKSPACE_LOW, PEG_WORKSPACE_HIGH)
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
        tip_target = np.clip(act[:3], PEG_WORKSPACE_LOW, PEG_WORKSPACE_HIGH)
        grip_cmd = float(np.clip(act[3], 0.0, 1.0))
        ik_err = 0.0
        for _ in range(self.substeps):
            ik_err = self._ik_step(tip_target, grip_cmd)
            mujoco.mj_step(self.model, self.data)
            self.max_peg_z = max(self.max_peg_z, float(self.data.xpos[self.peg_id][2]))
        info = {
            "ik_error": ik_err,
            "peg_error": self.peg_error(),
            "peg_xyz": self.get_peg_xyz(),
            "max_peg_z": self.max_peg_z,
            "extracted": self.was_extracted(),
            "inserted": self.is_inserted(),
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


class FrankaPegExpert:
    """7-phase closed-loop expert for vertical peg extraction & socket insertion."""

    def __init__(
        self,
        *,
        hover_z: float = 0.175,
        grasp_z: float = 0.062,
        insert_z: float = 0.064,
        max_step: float = 0.017,
    ):
        self.hover_z = float(hover_z)
        self.grasp_z = float(grasp_z)
        self.insert_z = float(insert_z)
        self.max_step = float(max_step)
        self.phase = "approach"
        self.hold_count = 0
        self._cmd_xyz: np.ndarray | None = None

    def reset(self, tip_xyz: np.ndarray) -> None:
        self.phase = "approach"
        self.hold_count = 0
        self._cmd_xyz = np.clip(tip_xyz.astype(np.float64), PEG_WORKSPACE_LOW, PEG_WORKSPACE_HIGH)

    def act(self, obs: np.ndarray) -> np.ndarray:
        tip_xyz = obs[8:11].astype(np.float64)
        peg_xyz = obs[11:14].astype(np.float64)
        src_xy = obs[14:16].astype(np.float64)
        dst_xy = obs[16:18].astype(np.float64)
        if self._cmd_xyz is None:
            self._cmd_xyz = np.clip(tip_xyz.copy(), PEG_WORKSPACE_LOW, PEG_WORKSPACE_HIGH)

        grip_cmd = 1.0
        step_limit = self.max_step
        if self.phase == "approach":
            goal = np.array([peg_xyz[0], peg_xyz[1], self.hover_z], dtype=np.float64)
            grip_cmd = 1.0
            if float(np.linalg.norm(tip_xyz[:2] - peg_xyz[:2])) < 0.010 and tip_xyz[2] > 0.145:
                self.phase = "descend"
        elif self.phase == "descend":
            goal = np.array([peg_xyz[0], peg_xyz[1], self.grasp_z], dtype=np.float64)
            grip_cmd = 1.0
            if (
                abs(tip_xyz[2] - self.grasp_z) < 0.008
                and float(np.linalg.norm(tip_xyz[:2] - peg_xyz[:2])) < 0.010
            ):
                self.phase = "close"
                self.hold_count = 0
        elif self.phase == "close":
            goal = np.array([peg_xyz[0], peg_xyz[1], self.grasp_z], dtype=np.float64)
            grip_cmd = 0.0
            self.hold_count += 1
            if self.hold_count >= 10:
                self.phase = "extract"
        elif self.phase == "extract":
            # Pull straight vertically out of the source socket before lateral motion.
            goal = np.array([src_xy[0], src_xy[1], self.hover_z], dtype=np.float64)
            grip_cmd = 0.0
            if tip_xyz[2] > 0.158:
                self.phase = "align"
        elif self.phase == "align":
            goal = np.array([dst_xy[0], dst_xy[1], self.hover_z], dtype=np.float64)
            grip_cmd = 0.0
            if float(np.linalg.norm(tip_xyz[:2] - dst_xy)) < 0.006:
                self.phase = "insert"
        elif self.phase == "insert":
            # Gentle vertical descent into the narrow 4-wall target socket.
            step_limit = 0.011
            goal = np.array([dst_xy[0], dst_xy[1], self.insert_z], dtype=np.float64)
            grip_cmd = 0.0
            if abs(tip_xyz[2] - self.insert_z) < 0.009:
                self.phase = "release"
                self.hold_count = 0
        elif self.phase == "release":
            goal = np.array([dst_xy[0], dst_xy[1], self.insert_z + 0.010], dtype=np.float64)
            grip_cmd = 1.0
            self.hold_count += 1
            if self.hold_count >= 6:
                self.phase = "retract"
        else:
            goal = np.array([dst_xy[0], dst_xy[1], 0.165], dtype=np.float64)
            grip_cmd = 1.0

        delta = goal - self._cmd_xyz
        norm = float(np.linalg.norm(delta))
        if norm > step_limit:
            delta = delta * (step_limit / norm)
        self._cmd_xyz = np.clip(self._cmd_xyz + delta, PEG_WORKSPACE_LOW, PEG_WORKSPACE_HIGH)
        return np.array(
            [self._cmd_xyz[0], self._cmd_xyz[1], self._cmd_xyz[2], grip_cmd], dtype=np.float32
        )


def rollout_franka_peg_expert(
    env: FrankaPegInsertEnv,
    *,
    seed: int,
    max_steps: int = 135,
    render: bool = False,
    camera: str = "demo",
) -> PegEpisodeTrace:
    obs = env.reset(seed=seed)
    expert = FrankaPegExpert()
    expert.reset(env.get_tip_xyz())

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ee_list: list[np.ndarray] = []
    peg_list: list[np.ndarray] = []
    frames: list[np.ndarray] | None = [] if render else None

    for _ in range(max_steps):
        action = expert.act(obs)
        obs_list.append(obs.copy())
        act_list.append(action.copy())
        ee_list.append(env.get_tip_xyz())
        peg_list.append(env.get_peg_xyz())
        if frames is not None:
            frames.append(env.render(camera=camera))
        obs, _ = env.step(action)
        if expert.phase == "retract" and env.is_inserted() and env.get_tip_xyz()[2] > 0.135:
            for _ in range(5):
                hold_act = expert.act(obs)
                obs_list.append(obs.copy())
                act_list.append(hold_act.copy())
                ee_list.append(env.get_tip_xyz())
                peg_list.append(env.get_peg_xyz())
                if frames is not None:
                    frames.append(env.render(camera=camera))
                obs, _ = env.step(hold_act)
            break

    return PegEpisodeTrace(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(act_list, dtype=np.float32),
        ee_xyz=np.asarray(ee_list, dtype=np.float32),
        peg_xyz=np.asarray(peg_list, dtype=np.float32),
        start_socket_xy=env.start_socket_xy.astype(np.float32).copy(),
        target_socket_xy=env.target_socket_xy.astype(np.float32).copy(),
        max_peg_z=env.max_peg_z,
        final_error=env.peg_error(),
        extracted=env.was_extracted(),
        inserted=env.is_inserted(),
        frames=frames,
    )
