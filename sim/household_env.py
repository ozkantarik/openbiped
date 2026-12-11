"""MuJoCo domestic household simulation environment for Series 2/3 chores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from description.generator import REPO_ROOT
from sim.engine import MuJoCoEngine, SimObservation


@dataclass
class HouseholdSnapshot:
    """Live poses and contact metrics of household objects and robot."""

    time_s: float
    robot_obs: SimObservation
    cup_pos: np.ndarray
    sponge_pos: np.ndarray
    laundry_pos: np.ndarray
    drawer_opening_m: float
    left_gripper_force_n: float
    right_gripper_force_n: float


class HouseholdSimEnv:
    """Wraps MuJoCoEngine with the domestic kitchen/living household scene."""

    def __init__(
        self,
        scene_path: Path | None = None,
        engine: MuJoCoEngine | None = None,
    ) -> None:
        if engine is not None:
            self.scene_path = engine.scene_path
            self.engine = engine
        else:
            self.scene_path = scene_path or (REPO_ROOT / "description" / "mjcf" / "household_scene.xml")
            self.engine = MuJoCoEngine(scene_path=self.scene_path)

        self._cup_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "household_cup")
        self._sponge_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "cleaning_sponge")
        self._laundry_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "laundry_box")
        self._drawer_jid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self._drawer_qadr = int(self.engine.model.jnt_qposadr[self._drawer_jid])

        self._cup_qadr = int(self.engine.model.jnt_qposadr[mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_joint")])
        self._sponge_qadr = int(self.engine.model.jnt_qposadr[mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "sponge_joint")])
        self._laundry_qadr = int(self.engine.model.jnt_qposadr[mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "laundry_joint")])

        self._left_grip_slices = [
            self.engine._sensor_slice(f"left_finger_{t}_site_touch") for t in ("left", "right")
        ]
        self._right_grip_slices = [
            self.engine._sensor_slice(f"right_finger_{t}_site_touch") for t in ("left", "right")
        ]

    def reset(
        self,
        pelvis_x_offset: float = 0.0,
        pelvis_y_offset: float = 0.0,
        pelvis_yaw_offset_rad: float = 0.0,
        object_jitter: dict[str, tuple[float, float]] | None = None,
    ) -> HouseholdSnapshot:
        obs = self.engine.reset(keyframe="stand")
        if pelvis_x_offset != 0.0 or pelvis_y_offset != 0.0 or pelvis_yaw_offset_rad != 0.0:
            self.engine.data.qpos[0] += pelvis_x_offset
            self.engine.data.qpos[1] += pelvis_y_offset
            if pelvis_yaw_offset_rad != 0.0:
                hy = 0.5 * float(pelvis_yaw_offset_rad)
                self.engine.data.qpos[3:7] = [np.cos(hy), 0.0, 0.0, np.sin(hy)]
        if object_jitter:
            adr_map = {
                "cup": self._cup_qadr,
                "sponge": self._sponge_qadr,
                "laundry_box": self._laundry_qadr,
            }
            for key, (dx, dy) in object_jitter.items():
                if key in adr_map:
                    qadr = adr_map[key]
                    self.engine.data.qpos[qadr] += float(dx)
                    self.engine.data.qpos[qadr + 1] += float(dy)
        mujoco.mj_forward(self.engine.model, self.engine.data)
        obs = self.engine.observe()
        return self.snapshot(obs)

    def snapshot(self, obs: SimObservation | None = None) -> HouseholdSnapshot:
        robot_obs = obs or self.engine.observe()
        lg_f = sum(float(self.engine.data.sensordata[a]) for a, _ in self._left_grip_slices)
        rg_f = sum(float(self.engine.data.sensordata[a]) for a, _ in self._right_grip_slices)
        return HouseholdSnapshot(
            time_s=robot_obs.time_s,
            robot_obs=robot_obs,
            cup_pos=self.engine.data.xpos[self._cup_bid].copy(),
            sponge_pos=self.engine.data.xpos[self._sponge_bid].copy(),
            laundry_pos=self.engine.data.xpos[self._laundry_bid].copy(),
            drawer_opening_m=float(self.engine.data.qpos[self._drawer_qadr]),
            left_gripper_force_n=lg_f,
            right_gripper_force_n=rg_f,
        )

    def step_pd(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray | None = None,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        t_ff: np.ndarray | None = None,
    ) -> HouseholdSnapshot:
        obs = self.engine.step_pd(q_des, dq_des=dq_des, kp=kp, kd=kd, t_ff=t_ff)
        return self.snapshot(obs)
