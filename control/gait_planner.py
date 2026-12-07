"""LIPM / ZMP trajectory generator and closed-loop stepping/walking controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from control.state_estimator import EstimatedState


@dataclass
class GaitConfig:
    """Parameters for LIPM bipedal stepping and walking."""

    step_period_s: float = 0.44
    double_support_ratio: float = 0.36
    step_height_m: float = 0.028
    lateral_sway_m: float = 0.035
    nominal_pelvis_z_m: float = 0.728
    hip_width_y_m: float = 0.105
    foot_forward_offset_m: float = 0.020
    ik_update_dt_s: float = 0.01  # 100 Hz IK reference update


class LIPMGaitPlanner:
    """Generates LIPM CoM sway and swing-foot references tracked via IK + balance feedback."""

    def __init__(self, kin: HumanoidKinematics, cfg: GaitConfig | None = None) -> None:
        self.kin = kin
        self.cfg = cfg or GaitConfig()
        self.balance = WholeBodyBalanceController(kin)
        # Boost stance ankle roll/pitch stiffness slightly for single-support tracking
        self.balance.kp[kin.jidx["left_ankle_roll"]] = 180.0
        self.balance.kp[kin.jidx["right_ankle_roll"]] = 180.0
        self.balance.kd[kin.jidx["left_ankle_roll"]] = 9.0
        self.balance.kd[kin.jidx["right_ankle_roll"]] = 9.0
        self._last_q_ik = kin.default_q.copy()
        self._last_ik_time = -1.0
        self._cached_targets: BalanceTargets | None = None

    def reset(self) -> None:
        self._last_q_ik = self.kin.default_q.copy()
        self._last_ik_time = -1.0
        self._cached_targets = None

    def _smoothstep(self, s: float) -> float:
        s = float(np.clip(s, 0.0, 1.0))
        return 0.5 * (1.0 - np.cos(np.pi * s))

    def compute_targets(
        self,
        t_s: float,
        vx_cmd: float = 0.12,
        vy_cmd: float = 0.0,
        wz_cmd: float = 0.0,
        settle_time_s: float = 0.5,
    ) -> BalanceTargets:
        """Compute joint targets and weight distribution at simulation time t_s."""
        if (
            self._cached_targets is not None
            and self._last_ik_time >= 0.0
            and (t_s - self._last_ik_time) < self.cfg.ik_update_dt_s
        ):
            return self._cached_targets

        q_des = self.kin.default_q.copy()
        T = self.cfg.step_period_s
        # Pre-sway cleanly during settle phase so step 0 lifts off from balanced stance
        if t_s < settle_time_s:
            alpha_z = self._smoothstep(min(1.0, t_s / (0.6 * settle_time_s)))
            z_foot_base = -(0.7438 - alpha_z * (0.7438 - self.cfg.nominal_pelvis_z_m))
            pre_sway = 0.0
            if t_s > 0.5 * settle_time_s:
                u_sw = (t_s - 0.5 * settle_time_s) / (0.5 * settle_time_s)
                # Shift toward right foot (-Y) smoothly before step 0
                pre_sway = -self.cfg.lateral_sway_m * 0.55 * self._smoothstep(u_sw)
            p_feet_des: dict[str, np.ndarray] = {}
            for side, sign in (("left", 1.0), ("right", -1.0)):
                p_tgt = np.array([self.cfg.foot_forward_offset_m, sign * self.cfg.hip_width_y_m - pre_sway, z_foot_base])
                p_feet_des[side] = p_tgt
                ql, _ = self.kin.solve_leg_ik(side, p_tgt, np.eye(3), q_init=self._last_q_ik)
                q_des[self.kin.leg_indices[side]] = ql
            com_des = self.kin.compute_com(q_des)
            p_ref = 0.5 * (p_feet_des["left"] + p_feet_des["right"])
            self._last_q_ik = q_des.copy()
            self._last_ik_time = t_s
            self._cached_targets = BalanceTargets(
                q_des=q_des,
                com_x_offset_m=0.018,
                com_y_offset_m=float(com_des[1] - p_ref[1]),
                com_vel_y_ref=0.0,
                left_weight_ratio=0.5,
                right_weight_ratio=0.5,
            )
            return self._cached_targets

        t_walk = t_s - settle_time_s
        step_idx = int(t_walk // T)
        phase = (t_walk % T) / T
        left_is_swing = (step_idx % 2) == 0

        # Shifted cosine sway: starts already swayed toward right (-Y) at t_walk=0!
        # At phase=0 (start of step 0), sin(pi*(0 + 0.18)) > 0, peak at phase=0.5 (mid-swing)
        sway_arg = np.pi * (t_walk / T + 0.18)
        raw_sin = float(np.sin(sway_arg))
        norm = float(np.tanh(1.8))
        com_y_shift = -self.cfg.lateral_sway_m * float(np.tanh(1.8 * raw_sin) / norm)
        d_tanh = (1.8 / (np.cosh(1.8 * raw_sin) ** 2)) / norm
        com_vel_y_ref = -self.cfg.lateral_sway_m * (np.pi / T) * float(np.cos(sway_arg)) * d_tanh

        ds = self.cfg.double_support_ratio
        ds_half = 0.5 * ds
        if phase < ds_half:
            swing_s = 0.0
            u_w = self._smoothstep(phase / max(ds_half, 1e-6))
            stance_w = 0.5 + 0.45 * u_w
            left_w, right_w = (1.0 - stance_w, stance_w) if left_is_swing else (stance_w, 1.0 - stance_w)
        elif phase < 1.0 - ds_half:
            swing_s = (phase - ds_half) / max(1.0 - ds, 1e-6)
            left_w, right_w = (0.05, 0.95) if left_is_swing else (0.95, 0.05)
        else:
            swing_s = 1.0
            u_w = self._smoothstep((phase - (1.0 - ds_half)) / max(ds_half, 1e-6))
            stance_w = 0.95 - 0.45 * u_w
            left_w, right_w = (1.0 - stance_w, stance_w) if left_is_swing else (stance_w, 1.0 - stance_w)

        step_dx = float(np.clip(vx_cmd * T, -0.10, 0.10))
        step_dy = float(np.clip(vy_cmd * T, -0.04, 0.04))

        z_base = -self.cfg.nominal_pelvis_z_m
        swing_z = self.cfg.step_height_m * float(np.sin(np.pi * swing_s))
        swing_x = self.cfg.foot_forward_offset_m + step_dx * (self._smoothstep(swing_s) - 0.5)
        stance_x = self.cfg.foot_forward_offset_m - step_dx * (self._smoothstep(swing_s) - 0.5)

        p_feet_des = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            is_sw = (side == "left" and left_is_swing) or (side == "right" and not left_is_swing)
            fx = swing_x if is_sw else stance_x
            fy = sign * self.cfg.hip_width_y_m - com_y_shift + (step_dy * (swing_s - 0.5) if is_sw else 0.0)
            fz = z_base + (swing_z if is_sw else 0.0)
            p_tgt = np.array([fx, fy, fz], dtype=np.float64)
            p_feet_des[side] = p_tgt
            ql, _ = self.kin.solve_leg_ik(side, p_tgt, np.eye(3), q_init=self._last_q_ik)
            q_des[self.kin.leg_indices[side]] = ql

        arm_amp = float(np.clip(vx_cmd * 0.45, -0.16, 0.16))
        arm_phase = np.sin(np.pi * swing_s) * (1.0 if left_is_swing else -1.0)
        q_des[self.kin.jidx["left_shoulder_pitch"]] += -arm_amp * arm_phase
        q_des[self.kin.jidx["right_shoulder_pitch"]] += arm_amp * arm_phase

        if abs(wz_cmd) > 1e-4:
            yaw_step = float(np.clip(wz_cmd * T * 0.5, -0.16, 0.16))
            sw_side = "left" if left_is_swing else "right"
            q_des[self.kin.jidx[f"{sw_side}_hip_yaw"]] += yaw_step * self._smoothstep(swing_s)

        com_des = self.kin.compute_com(q_des)
        p_ref_des = left_w * p_feet_des["left"] + right_w * p_feet_des["right"]
        com_x_ref = float(com_des[0] - p_ref_des[0])
        com_y_ref = float(com_des[1] - p_ref_des[1])

        self._last_q_ik = q_des.copy()
        self._last_ik_time = t_s
        self._cached_targets = BalanceTargets(
            q_des=q_des,
            com_x_offset_m=0.022 if vx_cmd > 0.02 else com_x_ref,
            com_y_offset_m=com_y_ref,
            com_vel_x_ref=vx_cmd,
            com_vel_y_ref=com_vel_y_ref,
            target_yaw_rad=wz_cmd * t_walk,
            left_weight_ratio=left_w,
            right_weight_ratio=right_w,
        )
        return self._cached_targets

    def step(
        self,
        t_s: float,
        q: np.ndarray,
        dq: np.ndarray,
        imu_gyro: np.ndarray,
        est: EstimatedState,
        vx_cmd: float = 0.12,
        vy_cmd: float = 0.0,
        wz_cmd: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        targets = self.compute_targets(t_s, vx_cmd=vx_cmd, vy_cmd=vy_cmd, wz_cmd=wz_cmd)
        return self.balance.step(q, dq, imu_gyro, est, targets)
