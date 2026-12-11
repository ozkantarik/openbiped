"""MuJoCo domestic household simulation environment for Series 2 chores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from description.generator import REPO_ROOT
from sim.depth_camera import EgocentricDepthCamera
from sim.domain_rand import DomainRandomizer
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
    drawer_handle_pos: np.ndarray
    left_gripper_force_n: float
    right_gripper_force_n: float


class HouseholdSimEnv:
    """Wraps MuJoCoEngine with the domestic kitchen/living household scene."""

    def __init__(
        self,
        scene_path: Path | None = None,
        domain_randomizer: DomainRandomizer | None = None,
    ) -> None:
        self.scene_path = scene_path or (REPO_ROOT / "description" / "mjcf" / "household_scene.xml")
        self.engine = MuJoCoEngine(scene_path=self.scene_path, domain_randomizer=domain_randomizer)
        self._base_frictions = self.engine.model.geom_friction.copy()
        self._cup_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "household_cup")
        self._sponge_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "cleaning_sponge")
        self._laundry_bid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, "laundry_box")
        self._drawer_jid = mujoco.mj_name2id(self.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self._drawer_qadr = int(self.engine.model.jnt_qposadr[self._drawer_jid])
        self._drawer_handle_gid = mujoco.mj_name2id(
            self.engine.model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle"
        )
        scene_bodies = {
            "world",
            "kitchen_counter",
            "kitchen_drawer",
            "household_cup",
            "cleaning_sponge",
            "laundry_box",
        }
        self.robot_body_ids = frozenset(
            bid
            for bid in range(1, self.engine.model.nbody)
            if mujoco.mj_id2name(self.engine.model, mujoco.mjtObj.mjOBJ_BODY, bid) not in scene_bodies
        )

        self._left_grip_slices = [
            self.engine._sensor_slice(f"left_finger_{t}_site_touch") for t in ("left", "right")
        ]
        self._right_grip_slices = [
            self.engine._sensor_slice(f"right_finger_{t}_site_touch") for t in ("left", "right")
        ]

    def reset(
        self, pelvis_x_offset: float = 0.0, drawer_opening_m: float = 0.0
    ) -> HouseholdSnapshot:
        obs = self.engine.reset(keyframe="stand")
        if pelvis_x_offset != 0.0:
            self.engine.data.qpos[0] += pelvis_x_offset
        if drawer_opening_m != 0.0:
            self.set_drawer_opening(drawer_opening_m)
        if pelvis_x_offset != 0.0 or drawer_opening_m != 0.0:
            mujoco.mj_forward(self.engine.model, self.engine.data)
            obs = self.engine.observe()
        return self.snapshot(obs)

    def set_drawer_opening(self, opening_m: float) -> None:
        """Place the articulated drawer at ``opening_m`` along its slide axis."""
        lo, hi = (float(v) for v in self.engine.model.jnt_range[self._drawer_jid])
        self.engine.data.qpos[self._drawer_qadr] = float(np.clip(opening_m, lo, hi))
        mujoco.mj_forward(self.engine.model, self.engine.data)

    def make_depth_camera(self, site_name: str = "head_camera_site") -> EgocentricDepthCamera:
        """Egocentric depth camera mounted on the named robot site."""
        forward_local = (0.0, 0.0, -1.0) if site_name.endswith("_hand_site") else (1.0, 0.0, 0.0)
        return EgocentricDepthCamera(
            self.engine.model,
            self.engine.data,
            site_name=site_name,
            forward_local=forward_local,
        )

    def set_friction_scale(self, scale: float) -> None:
        """Scale every geom's sliding friction from its nominal MJCF value."""
        self.engine.model.geom_friction[:, 0] = self._base_frictions[:, 0] * float(scale)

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
            drawer_handle_pos=self.engine.data.geom_xpos[self._drawer_handle_gid].copy(),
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
