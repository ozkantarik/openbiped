"""Lightweight finite-state / behavior-tree arbiter guarding skill transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from hal.interface import HardwareState


class RobotMode(str, Enum):
    IDLE = "idle"
    STANDING = "standing"
    WALKING = "walking"
    CROUCHING = "crouching"
    POINTING = "pointing"
    ESTOPPED = "estopped"


@dataclass(frozen=True)
class TransitionDecision:
    allowed: bool
    reason: str


class BehaviorArbiter:
    """Enforces physical, thermal, and kinematic safety preconditions on high-level skills."""

    def __init__(self, max_temp_c: float = 95.0, min_pelvis_z_m: float = 0.45, max_tilt_deg: float = 30.0) -> None:
        self.mode = RobotMode.STANDING
        self.max_temp_c = max_temp_c
        self.min_pelvis_z_m = min_pelvis_z_m
        self.max_tilt_deg = max_tilt_deg

    def check_preconditions(self, skill_name: str, state: HardwareState, **kwargs: float | str | list[float]) -> TransitionDecision:
        if skill_name == "emergency_stop":
            return TransitionDecision(True, "E-stop is always permitted")

        if state.estopped or self.mode == RobotMode.ESTOPPED:
            return TransitionDecision(False, "Rejected: robot is E-stopped (call reset_estop first)")

        roll_deg = abs(float(np.degrees(state.pelvis_rpy[0])))
        pitch_deg = abs(float(np.degrees(state.pelvis_rpy[1])))
        if state.pelvis_z < self.min_pelvis_z_m or roll_deg > self.max_tilt_deg or pitch_deg > self.max_tilt_deg:
            return TransitionDecision(
                False,
                f"Rejected: robot is fallen/tilted (z={state.pelvis_z:.2f}m, roll={roll_deg:.1f}deg, pitch={pitch_deg:.1f}deg)",
            )

        peak_temp = float(np.max(state.motor_temps_c))
        if peak_temp >= self.max_temp_c:
            return TransitionDecision(False, f"Rejected: motor thermal limit reached ({peak_temp:.1f} C)")

        if skill_name in ("stand", "point_hand", "crouch") and "duration_s" in kwargs:
            dur = float(kwargs["duration_s"])
            if not (math.isfinite(dur) and 0.05 <= dur <= 10.0):
                return TransitionDecision(False, f"Rejected: duration_s={dur} out of [0.05, 10.0] bounds")

        if skill_name == "walk_velocity":
            vx = float(kwargs.get("vx", 0.0))
            vy = float(kwargs.get("vy", 0.0))
            wz = float(kwargs.get("wz", 0.0))
            dur = float(kwargs.get("duration_s", 1.0))
            if not all(math.isfinite(x) for x in (vx, vy, wz, dur)):
                return TransitionDecision(False, "Rejected: non-finite velocity or duration argument")
            if abs(vx) > 0.25 or abs(vy) > 0.10 or abs(wz) > 0.50:
                return TransitionDecision(False, f"Rejected: velocity ({vx}, {vy}, {wz}) exceeds safe bounds")
            if not (0.1 <= dur <= 10.0):
                return TransitionDecision(False, f"Rejected: duration_s={dur} out of [0.1, 10.0] bounds")
            pz = kwargs.get("pelvis_z_m")
            if pz is not None:
                pzf = float(pz)
                if not (math.isfinite(pzf) and 0.58 <= pzf <= 0.75):
                    return TransitionDecision(False, f"Rejected: pelvis_z_m={pzf} out of [0.58, 0.75] bounds")

        if skill_name == "point_hand":
            side = str(kwargs.get("side", "right"))
            if side not in ("left", "right"):
                return TransitionDecision(False, f"Rejected: invalid side '{side}'")
            tgt = np.asarray(kwargs.get("target_xyz", [0.25, -0.18, 0.20]), dtype=np.float64)
            if tgt.shape != (3,) or not bool(np.all(np.isfinite(tgt))) or np.linalg.norm(tgt - np.array([0.0, 0.175 if side == "left" else -0.175, 0.355])) > 0.50:
                return TransitionDecision(False, "Rejected: hand target outside reachable arm workspace")

        if skill_name == "crouch":
            depth = float(kwargs.get("depth_m", 0.08))
            if not (math.isfinite(depth) and 0.0 <= depth <= 0.18):
                return TransitionDecision(False, f"Rejected: crouch depth_m={depth} out of [0.0, 0.18] bounds")

        return TransitionDecision(True, "ok")
