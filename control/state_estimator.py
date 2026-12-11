"""Floating-base state estimator fusing IMU, joint kinematics, and foot contacts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.kinematics import HumanoidKinematics, _rotx, _roty, _rotz


@dataclass
class EstimatedState:
    """Estimated floating-base pose, velocity, and CoM."""

    rpy: np.ndarray
    rot_wb: np.ndarray
    pelvis_pos: np.ndarray
    pelvis_vel: np.ndarray
    com_pos_world: np.ndarray
    left_in_contact: bool
    right_in_contact: bool


class FloatingBaseEstimator:
    """Complementary filter fusing gyro, accel, FK foot contacts, and encoder velocities."""

    def __init__(self, kin: HumanoidKinematics, dt: float = 0.002) -> None:
        self.kin = kin
        self.dt = dt
        sim_cfg = self.kin.spec.get("simulation", {})
        self.contact_threshold_n = float(sim_cfg.get("contact_detection_threshold_n", 15.0))
        self.attitude_filter_alpha = float(sim_cfg.get("attitude_filter_alpha", 0.012))
        self.rpy = np.zeros(3, dtype=np.float64)
        self.pelvis_pos = np.array([0.0, 0.0, 0.7438], dtype=np.float64)
        self.pelvis_vel = np.zeros(3, dtype=np.float64)
        self._prev_p_foot: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._anchor_xy: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._initialized = False

    def reset(
        self,
        init_z: float = 0.7438,
        init_rpy: np.ndarray | None = None,
        init_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.rpy = np.zeros(3, dtype=np.float64) if init_rpy is None else init_rpy.copy()
        self.pelvis_pos = np.array([float(init_xy[0]), float(init_xy[1]), init_z], dtype=np.float64)
        self.pelvis_vel = np.zeros(3, dtype=np.float64)
        self._prev_p_foot = {"left": None, "right": None}
        self._anchor_xy = {"left": None, "right": None}
        self._initialized = True

    def update(
        self,
        imu_gyro: np.ndarray,
        imu_acc: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        left_contacts: np.ndarray,
        right_contacts: np.ndarray,
    ) -> EstimatedState:
        # 1. Attitude complementary filter (gyro integration + accelerometer gravity correction)
        gyro_pred = self.rpy + imu_gyro * self.dt
        acc_norm = float(np.linalg.norm(imu_acc))
        if 8.2 < acc_norm < 11.4:
            ax, ay, az = float(imu_acc[0]), float(imu_acc[1]), float(imu_acc[2])
            acc_roll = float(np.arctan2(ay, az))
            acc_pitch = float(np.arctan2(-ax, np.sqrt(ay * ay + az * az)))
            alpha_att = self.attitude_filter_alpha
            self.rpy[0] = (1.0 - alpha_att) * gyro_pred[0] + alpha_att * acc_roll
            self.rpy[1] = (1.0 - alpha_att) * gyro_pred[1] + alpha_att * acc_pitch
            self.rpy[2] = gyro_pred[2]
        else:
            self.rpy = gyro_pred

        rot_wb = _rotz(float(self.rpy[2])) @ _roty(float(self.rpy[1])) @ _rotx(float(self.rpy[0]))

        # 2. Foot contact detection
        left_in = bool(np.sum(left_contacts) > self.contact_threshold_n)
        right_in = bool(np.sum(right_contacts) > self.contact_threshold_n)

        # 3. Kinematic velocity, height & stance-anchor XY odometry from stance feet
        kin_vels = []
        kin_zs = []
        kin_xys = []
        foot_loads = {"left": float(np.sum(left_contacts)), "right": float(np.sum(right_contacts))}
        for side, in_c in (("left", left_in), ("right", right_in)):
            p_foot_b, _ = self.kin.foot_pose(side, q)
            p_foot_w_rel = rot_wb @ p_foot_b
            prev = self._prev_p_foot[side]
            if in_c:
                if self._anchor_xy[side] is None and foot_loads[side] > 25.0:
                    self._anchor_xy[side] = self.pelvis_pos[:2] + p_foot_w_rel[:2]
                if self._anchor_xy[side] is not None:
                    kin_xys.append(self._anchor_xy[side] - p_foot_w_rel[:2])
                if prev is not None:
                    v_foot_b = (p_foot_b - prev) / self.dt
                    v_pelvis_b = -(v_foot_b + np.cross(imu_gyro, p_foot_b))
                    kin_vels.append(rot_wb @ v_pelvis_b)
                kin_zs.append(float(-p_foot_w_rel[2]))
            else:
                self._anchor_xy[side] = None
            self._prev_p_foot[side] = p_foot_b.copy()

        # Accelerometer world-frame linear acceleration
        acc_world = rot_wb @ imu_acc + np.array([0.0, 0.0, -9.81], dtype=np.float64)
        v_pred = self.pelvis_vel + acc_world * self.dt
        if kin_vels:
            v_kin = np.mean(kin_vels, axis=0)
            self.pelvis_vel = 0.72 * v_pred + 0.28 * v_kin
        else:
            self.pelvis_vel = 0.99 * v_pred

        self.pelvis_pos[:2] += self.pelvis_vel[:2] * self.dt
        if kin_xys:
            xy_kin = np.mean(kin_xys, axis=0)
            self.pelvis_pos[:2] = 0.75 * self.pelvis_pos[:2] + 0.25 * xy_kin
        if kin_zs:
            z_kin = float(np.mean(kin_zs))
            self.pelvis_pos[2] = 0.8 * (self.pelvis_pos[2] + self.pelvis_vel[2] * self.dt) + 0.2 * z_kin
        else:
            self.pelvis_pos[2] += self.pelvis_vel[2] * self.dt

        com_body = self.kin.compute_com(q)
        com_world = self.pelvis_pos + rot_wb @ com_body

        return EstimatedState(
            rpy=self.rpy.copy(),
            rot_wb=rot_wb,
            pelvis_pos=self.pelvis_pos.copy(),
            pelvis_vel=self.pelvis_vel.copy(),
            com_pos_world=com_world,
            left_in_contact=left_in,
            right_in_contact=right_in,
        )
