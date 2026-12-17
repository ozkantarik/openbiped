"""MuJoCo domestic household simulation environments (Kitchen + Laundry/Wardrobe)."""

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
    garment_pos: np.ndarray | None = None
    iron_pos: np.ndarray | None = None
    utility_item_pos: np.ndarray | None = None
    washer_door_rad: float = 0.0
    washer_drum_rad: float = 0.0
    wardrobe_door_rad: float = 0.0


def resolve_scene_path(scene: str | Path | None) -> Path:
    if isinstance(scene, Path):
        return scene
    if scene == "laundry_wardrobe":
        return REPO_ROOT / "description" / "mjcf" / "laundry_wardrobe_scene.xml"
    if scene in (None, "kitchen", "household"):
        return REPO_ROOT / "description" / "mjcf" / "household_scene.xml"
    return Path(scene)


class HouseholdSimEnv:
    """Wraps MuJoCoEngine with domestic kitchen or laundry/wardrobe scenes."""

    def __init__(
        self,
        scene_path: Path | None = None,
        engine: MuJoCoEngine | None = None,
        scene: str = "kitchen",
    ) -> None:
        self.scene_name = scene
        if engine is not None:
            self.scene_path = engine.scene_path
            self.engine = engine
        else:
            self.scene_path = scene_path or resolve_scene_path(scene)
            self.engine = MuJoCoEngine(scene_path=self.scene_path)

        m = self.engine.model

        def _bid(name: str) -> int:
            return int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name))

        def _jadr(name: str) -> int:
            jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name))
            return int(m.jnt_qposadr[jid]) if jid >= 0 else -1

        # Kitchen handles (may be -1 in laundry_wardrobe scene)
        self._cup_bid = _bid("household_cup")
        self._sponge_bid = _bid("cleaning_sponge")
        self._laundry_bid = _bid("laundry_box")
        self._drawer_qadr = _jadr("drawer_slide")
        self._cup_qadr = _jadr("cup_joint")
        self._sponge_qadr = _jadr("sponge_joint")
        self._laundry_qadr = _jadr("laundry_joint")

        # Laundry / Ironing / Wardrobe handles (may be -1 in kitchen scene)
        self._garment_bid = _bid("laundry_garment")
        self._iron_bid = _bid("steam_iron")
        self._utility_bid = _bid("utility_item")
        self._garment_qadr = _jadr("garment_joint")
        self._iron_qadr = _jadr("iron_joint")
        self._utility_qadr = _jadr("utility_item_joint")
        self._washer_door_qadr = _jadr("washer_door_hinge")
        self._washer_drum_qadr = _jadr("washer_drum_spin")
        self._wardrobe_door_qadr = _jadr("wardrobe_door_hinge")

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
                "laundry_garment": self._garment_qadr,
                "steam_iron": self._iron_qadr,
                "utility_item": self._utility_qadr,
            }
            for key, (dx, dy) in object_jitter.items():
                qadr = adr_map.get(key, -1)
                if qadr >= 0:
                    self.engine.data.qpos[qadr] += float(dx)
                    self.engine.data.qpos[qadr + 1] += float(dy)
        mujoco.mj_forward(self.engine.model, self.engine.data)
        obs = self.engine.observe()
        return self.snapshot(obs)

    def snapshot(self, obs: SimObservation | None = None) -> HouseholdSnapshot:
        robot_obs = obs or self.engine.observe()
        lg_f = sum(float(self.engine.data.sensordata[a]) for a, _ in self._left_grip_slices)
        rg_f = sum(float(self.engine.data.sensordata[a]) for a, _ in self._right_grip_slices)
        zero3 = np.zeros(3, dtype=np.float64)
        return HouseholdSnapshot(
            time_s=robot_obs.time_s,
            robot_obs=robot_obs,
            cup_pos=self.engine.data.xpos[self._cup_bid].copy() if self._cup_bid >= 0 else zero3.copy(),
            sponge_pos=self.engine.data.xpos[self._sponge_bid].copy() if self._sponge_bid >= 0 else zero3.copy(),
            laundry_pos=self.engine.data.xpos[self._laundry_bid].copy() if self._laundry_bid >= 0 else zero3.copy(),
            drawer_opening_m=float(self.engine.data.qpos[self._drawer_qadr]) if self._drawer_qadr >= 0 else 0.0,
            left_gripper_force_n=lg_f,
            right_gripper_force_n=rg_f,
            garment_pos=self.engine.data.xpos[self._garment_bid].copy() if self._garment_bid >= 0 else None,
            iron_pos=self.engine.data.xpos[self._iron_bid].copy() if self._iron_bid >= 0 else None,
            utility_item_pos=self.engine.data.xpos[self._utility_bid].copy() if self._utility_bid >= 0 else None,
            washer_door_rad=float(self.engine.data.qpos[self._washer_door_qadr]) if self._washer_door_qadr >= 0 else 0.0,
            washer_drum_rad=float(self.engine.data.qpos[self._washer_drum_qadr]) if self._washer_drum_qadr >= 0 else 0.0,
            wardrobe_door_rad=float(self.engine.data.qpos[self._wardrobe_door_qadr]) if self._wardrobe_door_qadr >= 0 else 0.0,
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
