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

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
FINGER_JOINTS = ("finger_joint1", "finger_joint2")

# Comfortable tabletop ready configuration with the gripper pointing straight down.
DEFAULT_HOME_Q = np.array(
    [0.0, -0.15, 0.0, -2.30, 0.0, 2.15, 0.78539816],
    dtype=np.float64,
)

# Closed finger tip offset along the Panda hand's local +Z axis (meters).
HAND_TO_TIP_Z = 0.103

# Safe Cartesian bounds for the fingertip pusher above the table.
WORKSPACE_LOW = np.array([0.26, -0.34, 0.026], dtype=np.float64)
WORKSPACE_HIGH = np.array([0.76, 0.34, 0.300], dtype=np.float64)

OBSTACLE_RADIUS = 0.036
OBSTACLE_HALF_Z = 0.048
OFF_TABLE_OBSTACLE = np.array([-2.0, -2.0], dtype=np.float64)


@dataclass
class RobotAddresses:
    jnt_ids: np.ndarray
    qpos: np.ndarray
    dof: np.ndarray
    ctrl: np.ndarray
    q_low: np.ndarray
    q_high: np.ndarray
    finger_qpos: np.ndarray
    gripper_ctrl_id: int
    block_qpos_adr: int
    block_dof_adr: int


@dataclass
class EpisodeTrace:
    obs: np.ndarray
    actions: np.ndarray
    ee_xyz: np.ndarray
    block_xy: np.ndarray
    target_xy: np.ndarray
    obstacle_xy: np.ndarray
    final_error: float
    success: bool
    hit_obstacle: bool = False
    mode_side: int = 0  # +1 = left (+Y), -1 = right (-Y), 0 = center/none
    frames: list[np.ndarray] | None = None


def _get_panda_xml_path() -> Path:
    if mujoco is None:
        raise ImportError(
            "Franka MuJoCo benchmark requires optional dependencies: pip install -e '.[mujoco]'"
        )
    try:
        from robot_descriptions import panda_mj_description
    except ImportError as exc:
        raise ImportError(
            "Franka MuJoCo benchmark requires optional dependencies: pip install -e '.[mujoco]'"
        ) from exc
    return Path(panda_mj_description.MJCF_PATH).resolve()


def build_franka_push_scene_xml(
    panda_xml_path: Path,
    block_xy: np.ndarray,
    target_xy: np.ndarray,
    obstacle_xy: np.ndarray,
    table_top_z: float = 0.0,
    block_half: float = 0.028,
) -> str:
    """Append a tabletop push-block (with optional central obstacle) scene to Menagerie Panda."""
    base_xml = panda_xml_path.read_text(encoding="utf-8")
    # Remove keyframes because adding the free-joint block changes nq.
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
    <camera name="demo" pos="1.08 -0.88 0.68" xyaxes="0.632 0.775 0 -0.375 0.306 0.875"/>
    <camera name="top" pos="0.52 0.0 0.96" xyaxes="0 1 0 -1 0 0"/>
    <light name="task_key_light" pos="0.5 -0.6 1.4" dir="0 0.3 -1" diffuse="0.85 0.85 0.85"/>
    <light name="task_fill_light" pos="0.4 0.8 1.2" dir="0 -0.4 -1" diffuse="0.35 0.35 0.40"/>
    <geom name="floor" type="plane" pos="0 0 {table_top_z - 2 * table_half_z:.4f}"
          size="3 3 0.05" rgba="0.93 0.94 0.96 1"/>
    <geom name="table" type="box" pos="0.52 0 {table_top_z - table_half_z:.4f}"
          size="0.44 0.40 {table_half_z:.4f}" rgba="0.84 0.82 0.77 1"
          friction="1.0 0.015 0.0001"/>
    <geom name="target_outer" type="cylinder"
          pos="{target_xy[0]:.4f} {target_xy[1]:.4f} {table_top_z + 0.0015:.4f}"
          size="0.060 0.0015" rgba="0.16 0.72 0.42 0.32" contype="0" conaffinity="0"/>
    <geom name="target_center" type="cylinder"
          pos="{target_xy[0]:.4f} {target_xy[1]:.4f} {table_top_z + 0.0020:.4f}"
          size="0.016 0.0015" rgba="0.10 0.60 0.32 0.85" contype="0" conaffinity="0"/>
    <geom name="obstacle" type="cylinder"
          pos="{obstacle_xy[0]:.4f} {obstacle_xy[1]:.4f} {table_top_z + OBSTACLE_HALF_Z:.4f}"
          size="{OBSTACLE_RADIUS:.4f} {OBSTACLE_HALF_Z:.4f}"
          rgba="0.86 0.16 0.22 1" friction="0.6 0.01 0.0001"/>
    <body name="block" pos="{block_xy[0]:.4f} {block_xy[1]:.4f} {table_top_z + block_half:.4f}">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="{block_half:.4f} {block_half:.4f} {block_half:.4f}"
            mass="0.08" rgba="0.95 0.48 0.12 1" friction="1.0 0.02 0.0001"/>
    </body>
    """
    return base_xml.replace("<worldbody>", "<worldbody>\n" + textwrap.dedent(scene), 1)


def _load_panda_scene(scene_xml: str, panda_xml_path: Path):
    panda_dir = panda_xml_path.parent
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_imeanflow_panda_push.xml",
        dir=panda_dir,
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


def _orientation_error(current_rot: np.ndarray, target_rot: np.ndarray) -> np.ndarray:
    """Compute 3D axis-angle rotation error from current_rot to target_rot."""
    r_err = target_rot @ current_rot.T
    return 0.5 * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )


class FrankaPushBlockEnv:
    """7-DoF Franka Panda MuJoCo tabletop push-block environment.

    Supports two task modes with a unified 16-dim observation layout:
      - `with_obstacle=True` (default): **Multimodal Obstacle Avoidance** — a
        crimson pillar sits directly between the block and target. Demonstrations
        split 50/50 around the left or right side, exposing why deterministic BC
        averages modes into the obstacle while generative iMeanFlow/Flow Matching
        commit cleanly to one side.
      - `with_obstacle=False`: Open-table push-block (obstacle parked off-table).

    Observation (16-dim):
        `[qpos_arm (7), tip_xyz (3), block_xy (2), target_xy (2), obstacle_xy (2)]`

    Action (3-dim):
        Desired fingertip pusher world position `(x, y, z)`, tracked by 6-DoF
        damped least-squares IK with top-down orientation stabilization.
    """

    obs_dim = 16
    action_dim = 3

    def __init__(
        self,
        *,
        with_obstacle: bool = True,
        table_top_z: float = 0.0,
        block_half: float = 0.028,
        substeps: int = 16,
        success_radius: float = 0.058,
        render_width: int = 640,
        render_height: int = 480,
    ):
        panda_xml_path = _get_panda_xml_path()
        self.with_obstacle = bool(with_obstacle)
        self.table_top_z = float(table_top_z)
        self.block_half = float(block_half)
        self.substeps = int(substeps)
        self.success_radius = float(success_radius)
        self.render_width = int(render_width)
        self.render_height = int(render_height)

        init_block = np.array([0.40, 0.00], dtype=np.float64)
        init_target = np.array([0.62, 0.00], dtype=np.float64)
        init_obstacle = (
            np.array([0.51, 0.00], dtype=np.float64)
            if self.with_obstacle
            else OFF_TABLE_OBSTACLE.copy()
        )
        scene_xml = build_franka_push_scene_xml(
            panda_xml_path,
            block_xy=init_block,
            target_xy=init_target,
            obstacle_xy=init_obstacle,
            table_top_z=self.table_top_z,
            block_half=self.block_half,
        )
        self.model = _load_panda_scene(scene_xml, panda_xml_path)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self._renderer: Any = None

        self.addresses = self._build_addresses()
        self.hand_id = int(self.model.body("hand").id)
        self.block_id = int(self.model.body("block").id)
        self.target_outer_id = int(self.model.geom("target_outer").id)
        self.target_center_id = int(self.model.geom("target_center").id)
        self.obstacle_geom_id = int(self.model.geom("obstacle").id)

        self.home_q = DEFAULT_HOME_Q.copy()
        self.target_rot = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
        self.target_xy = init_target.copy()
        self.obstacle_xy = init_obstacle.copy()
        self.joint_target = self.home_q.copy()
        self.reset(block_xy=init_block, target_xy=init_target, obstacle_xy=init_obstacle)

    def _build_addresses(self) -> RobotAddresses:
        jnt_ids = np.asarray([int(self.model.joint(n).id) for n in ARM_JOINTS], dtype=np.int64)
        qpos = np.asarray([int(self.model.joint(n).qposadr[0]) for n in ARM_JOINTS], dtype=np.int64)
        dof = np.asarray([int(self.model.joint(n).dofadr[0]) for n in ARM_JOINTS], dtype=np.int64)
        ctrl = np.asarray(
            [int(self.model.actuator(name=f"actuator{i}").id) for i in range(1, 8)], dtype=np.int64
        )
        # Index jnt_range by the exact arm joint IDs rather than [:7] because
        # `block_free` appears before `joint1` in worldbody.
        q_low = self.model.jnt_range[jnt_ids, 0].copy()
        q_high = self.model.jnt_range[jnt_ids, 1].copy()
        finger_qpos = np.asarray(
            [int(self.model.joint(n).qposadr[0]) for n in FINGER_JOINTS], dtype=np.int64
        )
        gripper_ctrl_id = int(self.model.actuator("actuator8").id)
        block_qpos_adr = int(self.model.joint("block_free").qposadr[0])
        block_dof_adr = int(self.model.joint("block_free").dofadr[0])
        return RobotAddresses(
            jnt_ids=jnt_ids,
            qpos=qpos,
            dof=dof,
            ctrl=ctrl,
            q_low=q_low,
            q_high=q_high,
            finger_qpos=finger_qpos,
            gripper_ctrl_id=gripper_ctrl_id,
            block_qpos_adr=block_qpos_adr,
            block_dof_adr=block_dof_adr,
        )

    def sample_task(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample randomized (block_xy, target_xy, obstacle_xy) configurations."""
        if self.with_obstacle:
            block_xy = np.array(
                [rng.uniform(0.36, 0.40), rng.uniform(-0.03, 0.03)], dtype=np.float64
            )
            target_xy = np.array(
                [rng.uniform(0.62, 0.66), rng.uniform(-0.03, 0.03)], dtype=np.float64
            )
            mid_xy = 0.5 * (block_xy + target_xy)
            obstacle_xy = mid_xy + np.array(
                [rng.uniform(-0.008, 0.008), rng.uniform(-0.008, 0.008)], dtype=np.float64
            )
            return block_xy, target_xy, obstacle_xy

        for _ in range(100):
            block_xy = np.array(
                [rng.uniform(0.42, 0.56), rng.uniform(-0.14, 0.14)], dtype=np.float64
            )
            target_xy = np.array(
                [rng.uniform(0.44, 0.62), rng.uniform(-0.16, 0.16)], dtype=np.float64
            )
            dist = float(np.linalg.norm(target_xy - block_xy))
            if 0.13 <= dist <= 0.24:
                return block_xy, target_xy, OFF_TABLE_OBSTACLE.copy()
        return (
            np.array([0.45, -0.10], dtype=np.float64),
            np.array([0.58, 0.08], dtype=np.float64),
            OFF_TABLE_OBSTACLE.copy(),
        )

    def get_tip_xyz(self, data: Any | None = None) -> np.ndarray:
        d = self.data if data is None else data
        hand_pos = d.xpos[self.hand_id]
        hand_rot = d.xmat[self.hand_id].reshape(3, 3)
        return (hand_pos + hand_rot[:, 2] * HAND_TO_TIP_Z).copy()

    def get_block_xy(self) -> np.ndarray:
        return self.data.xpos[self.block_id][:2].copy()

    def get_obs(self) -> np.ndarray:
        obs_xy = self.obstacle_xy if self.with_obstacle else np.zeros(2, dtype=np.float64)
        return np.concatenate(
            [
                self.data.qpos[self.addresses.qpos].copy(),
                self.get_tip_xyz(),
                self.get_block_xy(),
                self.target_xy.copy(),
                obs_xy,
            ]
        ).astype(np.float32)

    def block_error(self) -> float:
        return float(np.linalg.norm(self.get_block_xy() - self.target_xy))

    def block_obstacle_distance(self) -> float:
        if not self.with_obstacle:
            return 10.0
        return float(np.linalg.norm(self.get_block_xy() - self.obstacle_xy))

    def is_hitting_obstacle(self) -> bool:
        if not self.with_obstacle:
            return False
        # Contact threshold: obstacle radius + cube half-width + small tolerance
        return self.block_obstacle_distance() < (OBSTACLE_RADIUS + self.block_half + 0.008)

    def is_success(self) -> bool:
        return self.block_error() <= self.success_radius

    def reset(
        self,
        *,
        seed: int | None = None,
        block_xy: np.ndarray | None = None,
        target_xy: np.ndarray | None = None,
        obstacle_xy: np.ndarray | None = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        sampled_block, sampled_target, sampled_obs = self.sample_task(rng)
        block_xy = sampled_block if block_xy is None else np.asarray(block_xy, dtype=np.float64)
        target_xy = sampled_target if target_xy is None else np.asarray(target_xy, dtype=np.float64)
        if not self.with_obstacle:
            obstacle_xy = OFF_TABLE_OBSTACLE.copy()
        elif obstacle_xy is None:
            obstacle_xy = sampled_obs
        else:
            obstacle_xy = np.asarray(obstacle_xy, dtype=np.float64)

        self.target_xy = target_xy.copy()
        self.obstacle_xy = obstacle_xy.copy()
        self.model.geom_pos[self.target_outer_id, :2] = self.target_xy
        self.model.geom_pos[self.target_center_id, :2] = self.target_xy
        self.model.geom_pos[self.obstacle_geom_id, :2] = self.obstacle_xy
        self.model.geom_pos[self.obstacle_geom_id, 2] = (
            self.table_top_z + OBSTACLE_HALF_Z if self.with_obstacle else -2.0
        )

        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        self.data.qpos[self.addresses.qpos] = self.home_q
        self.data.qpos[self.addresses.finger_qpos] = 0.002

        adr = self.addresses.block_qpos_adr
        self.data.qpos[adr : adr + 7] = [
            block_xy[0],
            block_xy[1],
            self.table_top_z + self.block_half,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.ctrl[self.addresses.ctrl] = self.home_q
        self.data.ctrl[self.addresses.gripper_ctrl_id] = 0.0
        self.joint_target = self.home_q.copy()
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def apply_block_perturbation(self, delta_xy: np.ndarray) -> None:
        """Displace the block mid-episode to test reactive closed-loop recovery."""
        adr = self.addresses.block_qpos_adr
        new_x = float(np.clip(self.data.qpos[adr] + delta_xy[0], 0.34, 0.68))
        new_y = float(np.clip(self.data.qpos[adr + 1] + delta_xy[1], -0.24, 0.24))
        # Avoid teleporting the block directly inside the obstacle pillar.
        if self.with_obstacle:
            vec = np.array([new_x, new_y]) - self.obstacle_xy
            dist = float(np.linalg.norm(vec))
            min_clear = OBSTACLE_RADIUS + self.block_half + 0.025
            if dist < min_clear:
                unit = vec / max(dist, 1e-6)
                pushed = self.obstacle_xy + unit * min_clear
                new_x, new_y = float(pushed[0]), float(pushed[1])
        self.data.qpos[adr] = new_x
        self.data.qpos[adr + 1] = new_y
        self.data.qvel[self.addresses.block_dof_adr : self.addresses.block_dof_adr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _ik_step(self, tip_target_xyz: np.ndarray) -> float:
        tip_target = np.clip(tip_target_xyz, WORKSPACE_LOW, WORKSPACE_HIGH)
        self.ik_data.qpos[:] = self.data.qpos
        self.ik_data.qvel[:] = 0.0
        self.ik_data.qpos[self.addresses.qpos] = self.joint_target
        self.ik_data.qpos[self.addresses.finger_qpos] = 0.002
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
        J = np.vstack([Jp, 0.35 * Jr])
        err = np.concatenate([0.65 * pos_err, 0.20 * rot_err])

        damping = 0.015
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        J_pinv = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), np.eye(6))
        null_proj = np.eye(7) - J_pinv @ J
        dq_posture = null_proj @ (0.04 * (self.home_q - self.joint_target))

        q_next = self.joint_target + np.clip(dq + dq_posture, -0.045, 0.045)
        q_next = np.clip(q_next, self.addresses.q_low, self.addresses.q_high)
        self.joint_target = q_next
        self.data.ctrl[self.addresses.ctrl] = q_next
        self.data.ctrl[self.addresses.gripper_ctrl_id] = 0.0
        return float(np.linalg.norm(pos_err))

    def step(self, action_tip_xyz: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Track a 3D fingertip target for `self.substeps` MuJoCo simulation steps."""
        tip_target = np.clip(
            np.asarray(action_tip_xyz, dtype=np.float64), WORKSPACE_LOW, WORKSPACE_HIGH
        )
        ik_err = 0.0
        for _ in range(self.substeps):
            ik_err = self._ik_step(tip_target)
            mujoco.mj_step(self.model, self.data)
        info = {
            "ik_error": ik_err,
            "block_error": self.block_error(),
            "hit_obstacle": self.is_hitting_obstacle(),
            "success": self.is_success(),
            "tip_xyz": self.get_tip_xyz(),
            "block_xy": self.get_block_xy(),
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


class FrankaPushExpert:
    """Closed-loop geometric expert for open-table OR bimodal obstacle-avoidance pushing.

    When `with_obstacle=True`, `side` in `{+1, -1}` chooses whether to route
    around the left (+Y) or right (-Y) side of the crimson pillar via a smooth
    two-stage sub-goal push.
    """

    def __init__(
        self,
        *,
        with_obstacle: bool = True,
        side: int = 1,
        push_z: float = 0.032,
        hover_z: float = 0.145,
        behind_dist: float = 0.075,
        detour_offset: float = 0.160,
        max_step: float = 0.018,
    ):
        self.with_obstacle = bool(with_obstacle)
        self.side = 1 if side >= 0 else -1
        self.push_z = float(push_z)
        self.hover_z = float(hover_z)
        self.behind_dist = float(behind_dist)
        self.detour_offset = float(detour_offset)
        self.max_step = float(max_step)
        self.stage = "detour" if self.with_obstacle else "target"
        self.phase = "approach"
        self._cmd_xyz: np.ndarray | None = None

    def reset(self, tip_xyz: np.ndarray, *, side: int | None = None) -> None:
        if side is not None:
            self.side = 1 if side >= 0 else -1
        self.stage = "detour" if self.with_obstacle else "target"
        self.phase = "approach"
        self._cmd_xyz = np.clip(tip_xyz.astype(np.float64), WORKSPACE_LOW, WORKSPACE_HIGH)

    def _active_subgoal(
        self, block_xy: np.ndarray, target_xy: np.ndarray, obstacle_xy: np.ndarray
    ) -> np.ndarray:
        if not self.with_obstacle or self.stage == "target":
            return target_xy

        axis = target_xy - obstacle_xy
        axis_norm = float(np.linalg.norm(axis))
        axis = axis / max(axis_norm, 1e-6)
        perp = np.array([-axis[1], axis[0]], dtype=np.float64)
        # Push steeply outward before reaching the obstacle plane so both legs have >5cm clearance.
        detour_xy = obstacle_xy - 0.035 * axis + self.side * self.detour_offset * perp
        detour_xy = np.clip(detour_xy, WORKSPACE_LOW[:2] + 0.04, WORKSPACE_HIGH[:2] - 0.04)

        # Transition from detour stage to final target stage once block reaches wide clearance.
        rel_obs = block_xy - obstacle_xy
        lat_clear = float(np.dot(rel_obs, self.side * perp))
        if float(np.linalg.norm(block_xy - detour_xy)) < 0.042 or lat_clear > 0.145:
            self.stage = "target"
            self.phase = "lift"
            return target_xy
        return detour_xy

    def act(self, obs: np.ndarray) -> np.ndarray:
        tip_xyz = obs[7:10].astype(np.float64)
        block_xy = obs[10:12].astype(np.float64)
        target_xy = obs[12:14].astype(np.float64)
        obstacle_xy = obs[14:16].astype(np.float64)
        if self._cmd_xyz is None:
            self._cmd_xyz = np.clip(tip_xyz.copy(), WORKSPACE_LOW, WORKSPACE_HIGH)

        dist_final = float(np.linalg.norm(target_xy - block_xy))
        if dist_final < 0.045:
            self.phase = "done"

        subgoal_xy = self._active_subgoal(block_xy, target_xy, obstacle_xy)
        to_goal = subgoal_xy - block_xy
        dist_goal = float(np.linalg.norm(to_goal))
        direction = to_goal / max(dist_goal, 1e-6)

        behind_xy = np.clip(
            block_xy - self.behind_dist * direction,
            WORKSPACE_LOW[:2] + 0.015,
            WORKSPACE_HIGH[:2] - 0.015,
        )

        rel_tip = tip_xyz[:2] - block_xy
        along = float(np.dot(rel_tip, direction))
        lateral = float(np.linalg.norm(rel_tip - along * direction))

        if self.phase == "push" and (along > 0.018 or lateral > 0.055):
            self.phase = "lift"

        step_limit = self.max_step
        if self.phase == "lift":
            step_limit = 0.020
            goal = np.array([tip_xyz[0], tip_xyz[1], self.hover_z], dtype=np.float64)
            if tip_xyz[2] > 0.115:
                self.phase = "approach"
        elif self.phase == "approach":
            step_limit = 0.020
            goal = np.array([behind_xy[0], behind_xy[1], self.hover_z], dtype=np.float64)
            if float(np.linalg.norm(tip_xyz[:2] - behind_xy)) < 0.028 and tip_xyz[2] > 0.110:
                self.phase = "descend"
        elif self.phase == "descend":
            goal = np.array([behind_xy[0], behind_xy[1], self.push_z], dtype=np.float64)
            if (
                abs(tip_xyz[2] - self.push_z) < 0.014
                and float(np.linalg.norm(tip_xyz[:2] - behind_xy)) < 0.030
            ):
                self.phase = "push"
        elif self.phase == "push":
            if self.stage == "target":
                push_offset = min(0.008, 0.18 * dist_goal)
                if dist_final < 0.13:
                    step_limit = min(self.max_step, max(0.008, 0.10 * dist_final))
            else:
                push_offset = min(0.014, 0.25 * dist_goal)
            push_xy = block_xy + push_offset * direction
            goal = np.array([push_xy[0], push_xy[1], self.push_z], dtype=np.float64)
        else:
            goal = np.array([tip_xyz[0], tip_xyz[1], 0.105], dtype=np.float64)

        delta = goal - self._cmd_xyz
        norm = float(np.linalg.norm(delta))
        if norm > step_limit:
            delta = delta * (step_limit / norm)
        self._cmd_xyz = np.clip(self._cmd_xyz + delta, WORKSPACE_LOW, WORKSPACE_HIGH)
        return self._cmd_xyz.astype(np.float32)


def classify_path_side(block_xy_hist: np.ndarray, obstacle_xy: np.ndarray) -> int:
    """Classify whether a trajectory routed around the left (+1), right (-1), or center (0)."""
    if len(block_xy_hist) == 0:
        return 0
    lat = block_xy_hist[:, 1] - obstacle_xy[1]
    max_pos = float(np.max(lat))
    max_neg = float(np.min(lat))
    if max(max_pos, -max_neg) < 0.055:
        return 0
    return 1 if max_pos >= -max_neg else -1


def rollout_franka_expert(
    env: FrankaPushBlockEnv,
    *,
    seed: int,
    side: int | None = None,
    max_steps: int = 160,
    render: bool = False,
    camera: str = "demo",
) -> EpisodeTrace:
    """Run one closed-loop expert episode and return the recorded trace."""
    obs = env.reset(seed=seed)
    chosen_side = (1 if (seed % 2 == 0) else -1) if side is None else (1 if side >= 0 else -1)
    expert = FrankaPushExpert(with_obstacle=env.with_obstacle, side=chosen_side)
    expert.reset(env.get_tip_xyz(), side=chosen_side)

    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ee_list: list[np.ndarray] = []
    block_list: list[np.ndarray] = []
    frames: list[np.ndarray] | None = [] if render else None
    hit_obstacle = False

    for _ in range(max_steps):
        action = expert.act(obs)
        obs_list.append(obs.copy())
        act_list.append(action.copy())
        ee_list.append(env.get_tip_xyz())
        block_list.append(env.get_block_xy())
        if frames is not None:
            frames.append(env.render(camera=camera))
        obs, info = env.step(action)
        hit_obstacle = hit_obstacle or bool(info["hit_obstacle"])
        if expert.phase == "done" and env.is_success():
            for _ in range(6):
                hold_act = expert.act(obs)
                obs_list.append(obs.copy())
                act_list.append(hold_act.copy())
                ee_list.append(env.get_tip_xyz())
                block_list.append(env.get_block_xy())
                if frames is not None:
                    frames.append(env.render(camera=camera))
                obs, _ = env.step(hold_act)
            break

    block_arr = np.asarray(block_list, dtype=np.float32)
    return EpisodeTrace(
        obs=np.asarray(obs_list, dtype=np.float32),
        actions=np.asarray(act_list, dtype=np.float32),
        ee_xyz=np.asarray(ee_list, dtype=np.float32),
        block_xy=block_arr,
        target_xy=env.target_xy.astype(np.float32).copy(),
        obstacle_xy=env.obstacle_xy.astype(np.float32).copy(),
        final_error=env.block_error(),
        success=env.is_success(),
        hit_obstacle=hit_obstacle,
        mode_side=classify_path_side(block_arr, env.obstacle_xy) if env.with_obstacle else 0,
        frames=frames,
    )
