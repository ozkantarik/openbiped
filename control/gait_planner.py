"""Capture-Point (DCM) LIPM trajectory generator, closed-loop stepping, and SE(2) navigator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from control.state_estimator import EstimatedState


@dataclass
class GaitConfig:
    """Parameters for Capture-Point (DCM) LIPM bipedal stepping and walking."""

    step_period_s: float = 0.44
    double_support_ratio: float = 0.36
    step_height_m: float = 0.040
    lateral_sway_m: float = 0.036
    nominal_pelvis_z_m: float = 0.728
    hip_width_y_m: float = 0.105
    foot_forward_offset_m: float = 0.020
    ik_update_dt_s: float = 0.01  # 100 Hz IK reference update
    k_dcm_x: float = 0.12
    k_dcm_y: float = 0.14
    k_vel_x: float = 0.08
    k_vel_y: float = 0.06


class LIPMGaitPlanner:
    """Generates Capture-Point (DCM) feedback-stabilized CoM and foot trajectories."""

    def __init__(self, kin: HumanoidKinematics, cfg: GaitConfig | None = None) -> None:
        self.kin = kin
        self.cfg = cfg or GaitConfig()
        self.omega_0 = float(np.sqrt(9.81 / max(self.cfg.nominal_pelvis_z_m, 0.3)))
        self.balance = WholeBodyBalanceController(kin)
        self.balance.kp[kin.jidx["left_ankle_roll"]] = 200.0
        self.balance.kp[kin.jidx["right_ankle_roll"]] = 200.0
        self.balance.kd[kin.jidx["left_ankle_roll"]] = 10.0
        self.balance.kd[kin.jidx["right_ankle_roll"]] = 10.0
        self._last_q_ik = kin.default_q.copy()
        self._last_ik_time = -1.0
        self._cached_targets: BalanceTargets | None = None
        self._yaw_integral = 0.0
        self._prev_t = 0.0
        self._v_filt = np.zeros(2, dtype=np.float64)
        self.last_dcm_offset_xy = np.zeros(2, dtype=np.float64)
        self._cur_step_idx = -1
        self._st_start_dx = 0.0
        self._sw_start_dx = 0.0
        self._st_start_dy = 0.0
        self._sw_start_dy = 0.0
        self._last_sw_dx = 0.0
        self._last_st_dx = 0.0
        self._last_sw_dy = 0.0
        self._last_st_dy = 0.0
        self._slew_pz = self.cfg.nominal_pelvis_z_m

    def reset(self, init_yaw_rad: float = 0.0) -> None:
        self._last_q_ik = self.kin.default_q.copy()
        self._last_ik_time = -1.0
        self._cached_targets = None
        self._yaw_integral = float(init_yaw_rad)
        self._prev_t = 0.0
        self._v_filt.fill(0.0)
        self.last_dcm_offset_xy.fill(0.0)
        self._cur_step_idx = -1
        self._st_start_dx = 0.0
        self._sw_start_dx = 0.0
        self._st_start_dy = 0.0
        self._sw_start_dy = 0.0
        self._last_sw_dx = 0.0
        self._last_st_dx = 0.0
        self._last_sw_dy = 0.0
        self._last_st_dy = 0.0
        self._slew_pz = self.cfg.nominal_pelvis_z_m

    def _smoothstep(self, s: float) -> float:
        s = float(np.clip(s, 0.0, 1.0))
        return 0.5 * (1.0 - np.cos(np.pi * s))

    def compute_targets(
        self,
        t_s: float,
        vx_cmd: float = 0.12,
        vy_cmd: float = 0.0,
        wz_cmd: float = 0.0,
        settle_time_s: float = 0.45,
        est: EstimatedState | None = None,
        q_curr: np.ndarray | None = None,
        pelvis_z_m: float | None = None,
    ) -> BalanceTargets:
        """Compute joint targets, weight distribution, and DCM-corrected foot placements."""
        raw_pz = (
            self.cfg.nominal_pelvis_z_m
            if pelvis_z_m is None
            else float(np.clip(pelvis_z_m, 0.58, 0.7438))
        )
        dt_t = max(0.0, t_s - self._prev_t)
        self._prev_t = t_s
        if t_s >= settle_time_s and dt_t > 0.0 and dt_t < 0.1:
            max_dz = 0.20 * dt_t
            self._slew_pz = float(self._slew_pz + np.clip(raw_pz - self._slew_pz, -max_dz, max_dz))
        else:
            self._slew_pz = raw_pz
        target_pz = self._slew_pz
        if t_s >= settle_time_s and dt_t > 0.0 and dt_t < 0.1:
            self._yaw_integral += float(wz_cmd) * dt_t

        if est is not None:
            v_b = est.rot_wb.T @ est.pelvis_vel
            self._v_filt = 0.80 * self._v_filt + 0.20 * v_b[:2]

        if (
            self._cached_targets is not None
            and self._last_ik_time >= 0.0
            and abs(target_pz - getattr(self, "_last_target_pz", target_pz)) < 1e-4
            and (t_s - self._last_ik_time) < self.cfg.ik_update_dt_s
        ):
            return self._cached_targets

        q_des = self.kin.default_q.copy()
        T = self.cfg.step_period_s

        # Smooth settle & pre-sway before first step
        if t_s < settle_time_s:
            alpha_z = self._smoothstep(min(1.0, t_s / max(0.6 * settle_time_s, 1e-3)))
            z_foot_base = -(0.7438 - alpha_z * (0.7438 - target_pz))
            pre_sway = 0.0
            if t_s > 0.45 * settle_time_s:
                u_sw = (t_s - 0.45 * settle_time_s) / max(0.55 * settle_time_s, 1e-3)
                pre_sway = -self.cfg.lateral_sway_m * 0.58 * self._smoothstep(u_sw)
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
                target_yaw_rad=self._yaw_integral,
                left_weight_ratio=0.5,
                right_weight_ratio=0.5,
            )
            return self._cached_targets

        t_walk = t_s - settle_time_s
        ramp = self._smoothstep(min(1.0, t_walk / 0.35))
        vx_eff = float(vx_cmd) * ramp
        vy_eff = float(vy_cmd) * ramp
        wz_eff = float(wz_cmd) * ramp

        step_idx = int(t_walk // T)
        phase = (t_walk % T) / T
        left_is_swing = (step_idx % 2) == 0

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
            stance_w = 0.5 + 0.44 * u_w
            left_w, right_w = (1.0 - stance_w, stance_w) if left_is_swing else (stance_w, 1.0 - stance_w)
        elif phase < 1.0 - ds_half:
            swing_s = (phase - ds_half) / max(1.0 - ds, 1e-6)
            left_w, right_w = (0.06, 0.94) if left_is_swing else (0.94, 0.06)
        else:
            swing_s = 1.0
            u_w = self._smoothstep((phase - (1.0 - ds_half)) / max(ds_half, 1e-6))
            stance_w = 0.94 - 0.44 * u_w
            left_w, right_w = (1.0 - stance_w, stance_w) if left_is_swing else (stance_w, 1.0 - stance_w)

        # Capture Point / DCM feedback foot-placement correction (zero-bias relative to nominal pose)
        dcm_dx = 0.0
        dcm_dy = 0.0
        if est is not None and swing_s < 0.75:
            q_ref_obs = q_curr if q_curr is not None else self._last_q_ik
            com_b = self.kin.compute_com(q_ref_obs)
            p_lf, _ = self.kin.foot_pose("left", q_ref_obs)
            p_rf, _ = self.kin.foot_pose("right", q_ref_obs)
            p_mid = 0.5 * (p_lf + p_rf)
            com_nom = self.kin.compute_com(self._last_q_ik)
            p_lf_n, _ = self.kin.foot_pose("left", self._last_q_ik)
            p_rf_n, _ = self.kin.foot_pose("right", self._last_q_ik)
            p_mid_n = 0.5 * (p_lf_n + p_rf_n)
            err_com_b = (com_b[:2] - p_mid[:2]) - (com_nom[:2] - p_mid_n[:2])
            err_vel_b = np.array(
                [self._v_filt[0] - vx_eff, self._v_filt[1] - vy_eff],
                dtype=np.float64,
            )
            omega_eff = float(np.sqrt(9.81 / max(target_pz, 0.35))) if pelvis_z_m is not None else self.omega_0
            err_xi = err_com_b + err_vel_b / omega_eff
            dcm_dx = float(
                np.clip(
                    self.cfg.k_dcm_x * err_xi[0] + self.cfg.k_vel_x * err_vel_b[0],
                    -0.045,
                    0.045,
                )
            )
            dcm_dy = float(
                np.clip(
                    self.cfg.k_dcm_y * err_xi[1] + self.cfg.k_vel_y * err_vel_b[1],
                    -0.040,
                    0.040,
                )
            )
        elif est is not None:
            dcm_dx = float(self.last_dcm_offset_xy[0])
            dcm_dy = float(self.last_dcm_offset_xy[1])
        self.last_dcm_offset_xy[:] = (dcm_dx, dcm_dy)

        step_dx = float(np.clip(vx_eff * T, -0.10, 0.10))
        step_dy = float(np.clip(vy_eff * T, -0.045, 0.045))

        if step_idx != self._cur_step_idx:
            if self._cur_step_idx >= 0:
                self._st_start_dx = self._last_sw_dx
                self._sw_start_dx = self._last_st_dx
                self._st_start_dy = self._last_sw_dy
                self._sw_start_dy = self._last_st_dy
            else:
                self._st_start_dx = 0.0
                self._sw_start_dx = 0.0
                self._st_start_dy = 0.0
                self._sw_start_dy = 0.0
            self._cur_step_idx = step_idx

        z_base = -target_pz
        swing_z = self.cfg.step_height_m * float(np.sin(np.pi * swing_s))
        sw_alpha = self._smoothstep(swing_s)
        sw_end_dx = 0.5 * step_dx + dcm_dx
        st_end_dx = -0.5 * step_dx
        cur_sw_dx = (1.0 - sw_alpha) * self._sw_start_dx + sw_alpha * sw_end_dx
        cur_st_dx = (1.0 - sw_alpha) * self._st_start_dx + sw_alpha * st_end_dx

        sw_end_dy = 0.5 * step_dy + dcm_dy
        st_end_dy = -0.5 * step_dy
        cur_sw_dy = (1.0 - sw_alpha) * self._sw_start_dy + sw_alpha * sw_end_dy
        cur_st_dy = (1.0 - sw_alpha) * self._st_start_dy + sw_alpha * st_end_dy

        self._last_sw_dx = cur_sw_dx
        self._last_st_dx = cur_st_dx
        self._last_sw_dy = cur_sw_dy
        self._last_st_dy = cur_st_dy

        foff_eff = float(np.clip(self.cfg.foot_forward_offset_m * (vx_eff / 0.08), -0.005, self.cfg.foot_forward_offset_m))
        swing_x = foff_eff + cur_sw_dx
        stance_x = foff_eff + cur_st_dx

        p_feet_des = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            is_sw = (side == "left" and left_is_swing) or (side == "right" and not left_is_swing)
            fx = swing_x if is_sw else stance_x
            fy = sign * self.cfg.hip_width_y_m - com_y_shift + (cur_sw_dy if is_sw else cur_st_dy)
            fz = z_base + (swing_z if is_sw else 0.0)
            p_tgt = np.array([fx, fy, fz], dtype=np.float64)
            p_feet_des[side] = p_tgt
            ql, _ = self.kin.solve_leg_ik(side, p_tgt, np.eye(3), q_init=self._last_q_ik)
            q_des[self.kin.leg_indices[side]] = ql

        # Counter-swing arms smoothly for angular momentum cancellation
        arm_amp = float(np.clip(vx_eff * 0.45, -0.18, 0.18))
        arm_phase = np.sin(np.pi * swing_s) * (1.0 if left_is_swing else -1.0)
        q_des[self.kin.jidx["left_shoulder_pitch"]] += -arm_amp * arm_phase
        q_des[self.kin.jidx["right_shoulder_pitch"]] += arm_amp * arm_phase

        if abs(wz_eff) > 1e-4:
            yaw_step = float(np.clip(wz_eff * T * 0.55, -0.18, 0.18))
            sw_side = "left" if left_is_swing else "right"
            q_des[self.kin.jidx[f"{sw_side}_hip_yaw"]] += yaw_step * sw_alpha

        com_des = self.kin.compute_com(q_des)
        p_ref_des = left_w * p_feet_des["left"] + right_w * p_feet_des["right"]
        com_y_ref = float(com_des[1] - p_ref_des[1])

        self._last_q_ik = q_des.copy()
        self._last_ik_time = t_s
        self._last_target_pz = target_pz
        com_x_low = float(np.clip(0.012 + 0.08 * vx_eff, 0.004, 0.018))
        self._cached_targets = BalanceTargets(
            q_des=q_des,
            com_x_offset_m=0.018 if vx_eff > 0.02 else com_x_low,
            com_y_offset_m=com_y_ref,
            com_vel_x_ref=vx_eff,
            com_vel_y_ref=com_vel_y_ref + vy_eff,
            target_yaw_rad=self._yaw_integral,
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
        pelvis_z_m: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        targets = self.compute_targets(
            t_s,
            vx_cmd=vx_cmd,
            vy_cmd=vy_cmd,
            wz_cmd=wz_cmd,
            est=est,
            q_curr=q,
            pelvis_z_m=pelvis_z_m,
        )
        return self.balance.step(q, dq, imu_gyro, est, targets)


def _wrap_angle_rad(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class SE2WaypointNavigator:
    """Closed-loop SE(2) (x, y, yaw) velocity profiler driving LIPMGaitPlanner to a goal pose."""

    def __init__(
        self,
        max_vx: float = 0.20,
        max_vy: float = 0.06,
        max_wz: float = 0.35,
        pos_tol_m: float = 0.030,
        yaw_tol_rad: float = float(np.radians(3.5)),
    ) -> None:
        self.max_vx = max_vx
        self.max_vy = max_vy
        self.max_wz = max_wz
        self.pos_tol_m = pos_tol_m
        self.yaw_tol_rad = yaw_tol_rad

    def compute_velocity_command(
        self,
        est: EstimatedState,
        x_goal: float,
        y_goal: float,
        yaw_goal: float,
    ) -> tuple[tuple[float, float, float], bool]:
        """Compute body-frame (vx, vy, wz) command and return (cmd, reached)."""
        dx_w = float(x_goal - est.pelvis_pos[0])
        dy_w = float(y_goal - est.pelvis_pos[1])
        dist = float(np.hypot(dx_w, dy_w))
        yaw_cur = float(est.rpy[2])
        dyaw = _wrap_angle_rad(yaw_goal - yaw_cur)

        if dist <= self.pos_tol_m and abs(dyaw) <= self.yaw_tol_rad:
            return (0.0, 0.0, 0.0), True

        c, s = float(np.cos(yaw_cur)), float(np.sin(yaw_cur))
        ex_b = c * dx_w + s * dy_w
        ey_b = -s * dx_w + c * dy_w

        # When far (> 8 cm), steer heading toward waypoint first; near goal, align final yaw_goal
        heading_to_goal = float(np.arctan2(dy_w, dx_w))
        if dist > 0.09:
            yaw_err = _wrap_angle_rad(heading_to_goal - yaw_cur)
            align = max(0.0, float(np.cos(yaw_err)))
            vx = float(np.clip(0.85 * dist * align, -0.08, self.max_vx))
            vy = float(np.clip(0.35 * ey_b, -self.max_vy, self.max_vy))
            wz = float(np.clip(0.95 * yaw_err, -self.max_wz, self.max_wz))
        else:
            vx = float(np.clip(0.75 * ex_b, -self.max_vx * 0.6, self.max_vx * 0.7))
            vy = float(np.clip(0.55 * ey_b, -self.max_vy, self.max_vy))
            wz = float(np.clip(0.90 * dyaw, -self.max_wz, self.max_wz))
        return (vx, vy, wz), False
