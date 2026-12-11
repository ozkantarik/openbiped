"""Whole-body standing balance controller with gravity compensation and CoM/attitude feedback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.kinematics import HumanoidKinematics
from control.state_estimator import EstimatedState


@dataclass
class BalanceTargets:
    """High-level posture and contact targets for whole-body balance."""

    q_des: np.ndarray
    dq_des: np.ndarray | None = None
    com_x_offset_m: float | None = None
    com_y_offset_m: float | None = None
    com_vel_x_ref: float = 0.0
    com_vel_y_ref: float = 0.0
    target_roll_rad: float = 0.0
    target_pitch_rad: float = 0.0
    target_yaw_rad: float = 0.0
    left_weight_ratio: float = 0.5
    right_weight_ratio: float = 0.5


class WholeBodyBalanceController:
    """Combines analytical leg gravity compensation, joint PD, and ankle/hip CoM strategy."""

    def __init__(self, kin: HumanoidKinematics) -> None:
        self.kin = kin
        self.spec = kin.spec
        self.nu = kin.nu
        self.kp = np.array([j["kp"] for j in self.spec["joints"]], dtype=np.float64)
        self.kd = np.array([j["kd"] for j in self.spec["joints"]], dtype=np.float64)
        families = self.spec["actuator_families"]
        self.torque_limits = np.array(
            [families[j["family"]]["peak_torque_nm"] for j in self.spec["joints"]],
            dtype=np.float64,
        )
        self.g = 9.81
        # Upper body mass carried by legs in standing
        self.supported_mass = self.kin.total_mass - 2.0 * self.kin.masses["foot"]
        # Scale the neutral CoM lead with morphology so presets of any size stand cleanly.
        nominal_pelvis_z = float(
            self.spec["robot"].get("nominal_standing_pelvis_z_m", 0.74384)
        )
        self.default_com_x_offset_m = 0.018 * nominal_pelvis_z / 0.74384

    def compute_gravity_feedforward(
        self,
        q: np.ndarray,
        left_weight: float = 0.5,
        right_weight: float = 0.5,
    ) -> np.ndarray:
        """Compute static leg support feedforward torques via foot Jacobians."""
        tau_ff = np.zeros(self.nu, dtype=np.float64)
        total_w = max(left_weight + right_weight, 1e-6)
        w_l = left_weight / total_w
        w_r = right_weight / total_w

        for side, w in (("left", w_l), ("right", w_r)):
            if w <= 1e-3:
                continue
            idx = self.kin.leg_indices[side]
            J_leg = self.kin.compute_leg_jacobian(side, q[idx])[:3, :]
            # Downward force exerted by foot onto floor -> tau = J^T * (0, 0, -F_support)
            f_foot = np.array([0.0, 0.0, -w * self.supported_mass * self.g], dtype=np.float64)
            tau_ff[idx] = J_leg.T @ f_foot

        # Upper-body gravity compensation via arm Jacobians + waist pitch moment arm
        m_wrist_hand = (
            self.kin.masses["wrist_yaw_link"]
            + self.kin.masses["hand_palm"]
            + 2.0 * self.kin.masses["finger"]
            + 0.5 * self.kin.masses["forearm"]
        )
        m_arm_total = self.kin.masses["upper_arm"] + self.kin.masses["forearm"] + self.kin.masses["wrist_yaw_link"] + self.kin.masses["hand_palm"] + 2.0 * self.kin.masses["finger"]
        wp = float(q[self.kin.jidx["waist_pitch"]])
        wy = float(q[self.kin.jidx["waist_yaw"]])
        m_upper = self.kin.masses["torso"] + self.kin.masses["head"] + 2.0 * m_arm_total
        tau_ff[self.kin.jidx["waist_pitch"]] = -m_upper * self.g * 0.18 * np.sin(wp)
        f_up_arm = np.array([0.0, 0.0, m_wrist_hand * self.g], dtype=np.float64)
        for side in ("left", "right"):
            arm_idx = self.kin.arm_indices[side]
            J_arm = self.kin.compute_hand_jacobian(side, q[arm_idx], waist_yaw=wy, waist_pitch=wp)[:3, :]
            tau_ff[arm_idx] = J_arm.T @ f_up_arm
            sp_i = self.kin.jidx[f"{side}_shoulder_pitch"]
            tau_ff[sp_i] += self.kin.masses["upper_arm"] * self.g * 0.115 * np.sin(q[sp_i] + wp)
        return tau_ff

    def step(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        imu_gyro: np.ndarray,
        est: EstimatedState,
        targets: BalanceTargets,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (q_cmd, dq_cmd, kp, kd, t_ff) for the 500 Hz PD layer."""
        q_cmd = targets.q_des.copy()
        dq_cmd = np.zeros(self.nu, dtype=np.float64) if targets.dq_des is None else targets.dq_des.copy()

        # Compute CoM position relative to center of feet in world-aligned horizontal plane
        com_body = self.kin.compute_com(q)
        p_lf, _ = self.kin.foot_pose("left", q)
        p_rf, _ = self.kin.foot_pose("right", q)
        w_sum = max(targets.left_weight_ratio + targets.right_weight_ratio, 1e-6)
        p_feet_ref = (
            targets.left_weight_ratio * p_lf + targets.right_weight_ratio * p_rf
        ) / w_sum
        com_rel_world = est.rot_wb @ (com_body - p_feet_ref)

        roll = float(est.rpy[0])
        pitch = float(est.rpy[1])
        wx = float(imu_gyro[0])
        wy = float(imu_gyro[1])

        err_pitch = targets.target_pitch_rad - pitch
        err_roll = targets.target_roll_rad - roll
        com_x_offset = (
            self.default_com_x_offset_m if targets.com_x_offset_m is None else targets.com_x_offset_m
        )
        com_y_offset = 0.0 if targets.com_y_offset_m is None else targets.com_y_offset_m
        err_com_x = com_x_offset - float(com_rel_world[0])
        err_com_y = com_y_offset - float(com_rel_world[1])

        v_body = est.rot_wb.T @ est.pelvis_vel

        # Ankle + Hip strategy corrections (sign-verified against +X forward, +Y left, +Z up)
        # Backward lean (pitch < 0, err_pitch > 0, err_com_x > 0) -> dorsiflex ankle (< 0), flex hip (> 0)
        err_vx = targets.com_vel_x_ref - float(v_body[0])
        pitch_effort = 0.70 * err_pitch - 0.08 * wy + 0.85 * err_com_x + 0.10 * err_vx
        pitch_fb_ankle = -pitch_effort
        pitch_fb_hip = 0.45 * pitch_effort

        # Right tilt (roll > 0, err_roll < 0, com_y < 0 -> err_com_y > 0) -> positive ankle_roll/hip_roll pushes left (+Y)
        err_vy = targets.com_vel_y_ref - float(v_body[1])
        roll_effort = 0.70 * err_roll - 0.08 * wx - 1.5 * err_com_y - 0.10 * err_vy
        roll_fb_ankle = -roll_effort
        roll_fb_hip = -0.35 * err_roll + 0.04 * wx
        yaw_fb = 0.35 * (float(est.rpy[2]) - targets.target_yaw_rad) + 0.04 * float(imu_gyro[2])

        for side, w in (("left", targets.left_weight_ratio), ("right", targets.right_weight_ratio)):
            if w > 0.15:
                ap = self.kin.jidx[f"{side}_ankle_pitch"]
                ar = self.kin.jidx[f"{side}_ankle_roll"]
                hp = self.kin.jidx[f"{side}_hip_pitch"]
                hr = self.kin.jidx[f"{side}_hip_roll"]
                hy = self.kin.jidx[f"{side}_hip_yaw"]
                q_cmd[ap] += np.clip(pitch_fb_ankle, -0.25, 0.25)
                q_cmd[hp] += np.clip(pitch_fb_hip, -0.25, 0.25)
                q_cmd[ar] += np.clip(roll_fb_ankle, -0.20, 0.20)
                q_cmd[hr] += np.clip(roll_fb_hip, -0.20, 0.20)
                q_cmd[hy] += np.clip(yaw_fb, -0.15, 0.15)

        q_cmd = np.clip(q_cmd, self.kin.q_min, self.kin.q_max)
        t_ff = self.compute_gravity_feedforward(
            q,
            left_weight=targets.left_weight_ratio,
            right_weight=targets.right_weight_ratio,
        )
        return q_cmd, dq_cmd, self.kp.copy(), self.kd.copy(), t_ff
