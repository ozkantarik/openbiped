"""Closed-loop MuJoCo household presets: Wash & Hang, Ironing, Fold & Wardrobe Storage, Spatial Memory Fetch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from cognitive.chore_registry import register_chore
from cognitive.spatial_memory import SpatialMemory, canonical_item_name
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner, SE2WaypointNavigator
from control.household_tasks import R_PALM_FORWARD, ChoreResult
from control.kinematics import HumanoidKinematics, _rotx, _roty, _rotz
from control.state_estimator import EstimatedState, FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL
from perception.camera import EgocentricDepthCamera
from perception.scene_tracker import (
    ActiveGazeController,
    TabletopPerceptionPipeline,
    _cluster_points,
)
from sim.household_env import HouseholdSimEnv, HouseholdSnapshot
from sim.telemetry import TelemetryLogger


class LaundryWardrobeExecutor:
    """Executes washing-machine, drying-rack, ironing, wardrobe storage & spatial-memory retrieval chores."""

    def __init__(
        self,
        env: HouseholdSimEnv | None = None,
        hal: MuJoCoHAL | None = None,
        memory: SpatialMemory | None = None,
    ) -> None:
        if hal is not None and env is None:
            self.hal = hal
            self.env = HouseholdSimEnv(engine=hal.engine, scene="laundry_wardrobe")
        else:
            self.env = env or HouseholdSimEnv(scene="laundry_wardrobe")
            self.hal = hal or MuJoCoHAL(engine=self.env.engine)

        self.memory = memory or SpatialMemory()
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)
        self.est = FloatingBaseEstimator(self.kin, dt=self.env.engine.dt)
        self.camera = EgocentricDepthCamera(self.env.engine.model, seed=99)
        self.gaze = ActiveGazeController(self.kin)
        self.perception = TabletopPerceptionPipeline(self.kin)
        self.gait = LIPMGaitPlanner(self.kin)
        self.nav = SE2WaypointNavigator()

    def _perceive_zone(
        self,
        snap: HouseholdSnapshot,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        z_range: tuple[float, float] = (0.768, 0.88),
        gaze_yaw: float = 0.0,
        gaze_pitch: float = 0.54,
        logger: TelemetryLogger | None = None,
        stats: dict[str, float] | None = None,
    ) -> tuple[HouseholdSnapshot, np.ndarray | None, int]:
        """Use CPU depth rays + FK + estimator snapshot to verify object presence in ROI without mutating state."""
        obs = snap.robot_obs
        rpy = self.est.rpy
        st = EstimatedState(
            rpy=rpy,
            rot_wb=_rotz(float(rpy[2])) @ _roty(float(rpy[1])) @ _rotx(float(rpy[0])),
            pelvis_pos=self.est.pelvis_pos,
            pelvis_vel=self.est.pelvis_vel,
            com_pos_world=obs.com_pos,
            left_in_contact=True,
            right_in_contact=True,
        )
        frame = self.camera.capture(self.env.engine.data, add_noise=False)
        _, pts_w = self.perception.frame_to_world_points(frame, obs.q, st)
        if len(pts_w) == 0:
            return snap, None, 0
        mask = (
            (pts_w[:, 0] >= x_range[0])
            & (pts_w[:, 0] <= x_range[1])
            & (pts_w[:, 1] >= y_range[0])
            & (pts_w[:, 1] <= y_range[1])
            & (pts_w[:, 2] >= z_range[0])
            & (pts_w[:, 2] <= z_range[1])
        )
        pts_roi = pts_w[mask]
        clusters = _cluster_points(pts_roi, radius_m=0.04, min_pts=3)
        if not clusters:
            return snap, None, int(len(pts_roi))
        best = max(clusters, key=len)
        return snap, np.mean(best, axis=0), int(len(best))

    def _set_gripper(self, q_des: np.ndarray, side: str, opening_m: float) -> None:
        for idx in self.kin.gripper_indices[side]:
            q_des[idx] = opening_m

    def _step_via_safety(
        self,
        q_c: np.ndarray,
        dq_c: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        t_ff: np.ndarray,
    ) -> HouseholdSnapshot:
        self.hal.write_commands(ActuatorCommand(q_des=q_c, dq_des=dq_c, kp=kp, kd=kd, t_ff=t_ff))
        return self.env.snapshot(self.hal._last_obs)

    def _get_est(self, snap: HouseholdSnapshot) -> EstimatedState:
        o = snap.robot_obs
        return self.est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)

    def _world_to_pelvis(self, st: EstimatedState, world_xyz: np.ndarray) -> np.ndarray:
        return st.rot_wb.T @ (world_xyz - st.pelvis_pos)

    def _boost_gains(self, side: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        kp_saved = self.balance.kp.copy()
        kd_saved = self.balance.kd.copy()
        wy_i, wp_i = self.kin.jidx["waist_yaw"], self.kin.jidx["waist_pitch"]
        self.balance.kp[wy_i] *= 2.8
        self.balance.kd[wy_i] *= 1.6
        self.balance.kp[wp_i] *= 2.2
        self.balance.kd[wp_i] *= 1.35
        sides = ("left", "right") if side is None else (side,)
        for s in sides:
            idx = self.kin.arm_indices[s]
            self.balance.kp[idx] *= 2.1
            self.balance.kd[idx] *= 1.35
        return kp_saved, kd_saved

    def _restore_gains(self, kp_saved: np.ndarray, kd_saved: np.ndarray) -> None:
        self.balance.kp[:] = kp_saved
        self.balance.kd[:] = kd_saved

    def reset_or_continue(self, reset_scene: bool = True) -> HouseholdSnapshot:
        if reset_scene:
            snap = self.env.reset()
            o = snap.robot_obs
            self.est.reset(
                init_z=float(o.pelvis_pos[2]),
                init_rpy=o.pelvis_rpy,
                init_xy=(float(o.pelvis_pos[0]), float(o.pelvis_pos[1])),
            )
            self.hal._last_obs = o
            self.hal.safety.reset_estop()
            self.hal.safety.temps_c.fill(self.hal.safety.cfg.ambient_temp_c)
            self.hal.safety.heartbeat(float(o.time_s))
            self._get_est(snap)
            return snap
        snap = self.env.snapshot()
        self.hal._last_obs = snap.robot_obs
        self.hal.safety.heartbeat(float(snap.robot_obs.time_s))
        return self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), self.kin.default_q.copy(), 0.35)

    def _plan_arm_pose(
        self,
        q_base: np.ndarray,
        side: str,
        pelvis_target: np.ndarray,
        target_rot: np.ndarray | None,
        waist_pitch: float,
        waist_yaw: float = 0.0,
    ) -> np.ndarray:
        q_out = q_base.copy()
        q_out[self.kin.jidx["waist_yaw"]] = waist_yaw
        q_out[self.kin.jidx["waist_pitch"]] = waist_pitch
        q_arm, _ = self.kin.solve_arm_ik(
            side,
            pelvis_target,
            q_init=q_out,
            waist_yaw=waist_yaw,
            waist_pitch=waist_pitch,
            target_rot=target_rot,
            max_iter=240,
        )
        q_out[self.kin.arm_indices[side]] = q_arm
        return q_out

    def _run_interpolated_phase(
        self,
        snap: HouseholdSnapshot,
        q_start: np.ndarray,
        q_end: np.ndarray,
        duration_s: float,
        com_x_offset_m: float = 0.012,
        gaze_target_world: np.ndarray | None = None,
        drum_spin_vel: float = 0.0,
        logger: TelemetryLogger | None = None,
        stats: dict[str, float] | None = None,
    ) -> HouseholdSnapshot:
        steps = max(1, int(round(duration_s / self.env.engine.dt)))
        ny_i = self.kin.jidx["neck_yaw"]
        np_i = self.kin.jidx["neck_pitch"]
        drum_vadr = -1
        if self.env._washer_drum_qadr >= 0 and drum_spin_vel != 0.0:
            jid = int(mujoco.mj_name2id(self.env.engine.model, mujoco.mjtObj.mjOBJ_JOINT, "washer_drum_spin"))
            drum_vadr = int(self.env.engine.model.jnt_dofadr[jid])

        for k in range(steps):
            s = float(k + 1) / float(steps)
            alpha = 0.5 * (1.0 - np.cos(np.pi * s))
            q_des = (1.0 - alpha) * q_start + alpha * q_end
            st = self._get_est(snap)
            if gaze_target_world is not None:
                tgt_p = self._world_to_pelvis(st, gaze_target_world)
                ny, npitch = self.gaze.track_target(tgt_p, snap.robot_obs.q)
                q_des[ny_i] = (1.0 - alpha) * q_start[ny_i] + alpha * ny
                q_des[np_i] = (1.0 - alpha) * q_start[np_i] + alpha * npitch
            if drum_vadr >= 0:
                self.env.engine.data.qvel[drum_vadr] = float(drum_spin_vel)
            hold_yaw = getattr(self, "_hold_yaw_rad", None)
            tgt = BalanceTargets(
                q_des=q_des,
                com_x_offset_m=com_x_offset_m,
                target_yaw_rad=float(st.rpy[2]) if hold_yaw is None else float(hold_yaw),
            )
            o = snap.robot_obs
            qc, dqc, kp, kd, tff = self.balance.step(o.q, o.dq, o.imu_gyro, st, tgt)
            for s_side in ("left", "right"):
                for gi in self.kin.gripper_indices[s_side]:
                    qc[gi] = q_des[gi]
            snap = self._step_via_safety(qc, dqc, kp, kd, tff)
            if stats is not None:
                tilt = float(np.degrees(max(abs(snap.robot_obs.pelvis_rpy[0]), abs(snap.robot_obs.pelvis_rpy[1]))))
                stats["max_tilt_deg"] = max(stats["max_tilt_deg"], tilt)
                stats["min_pelvis_z_m"] = min(stats["min_pelvis_z_m"], float(snap.robot_obs.pelvis_pos[2]))
            if logger is not None and (k % self.env.engine.decimation == 0):
                o2 = snap.robot_obs
                logger.log(
                    o2.time_s,
                    o2.com_pos,
                    o2.pelvis_pos,
                    o2.pelvis_rpy,
                    o2.q,
                    o2.dq,
                    o2.tau_applied,
                    self.env.engine.torque_limits,
                    o2.left_grf_z,
                    o2.right_grf_z,
                )
            if self.hal.safety.estopped:
                break
        return snap

    def _open_washer_door(self, snap: HouseholdSnapshot, logger: TelemetryLogger, stats: dict[str, float]) -> HouseholdSnapshot:
        """Swing washer door outward (-0.8..-1.2 rad) using left hand hooking washer_handle from current door angle."""
        kp_s, kd_s = self._boost_gains("left")
        try:
            st = self._get_est(snap)
            q_cur = snap.robot_obs.q.copy()
            theta = float(snap.washer_door_rad)
            hx = 0.422 + (-0.036) * float(np.cos(theta)) - (-0.155) * float(np.sin(theta))
            hy = 0.412 + (-0.036) * float(np.sin(theta)) + (-0.155) * float(np.cos(theta))
            wp, wy = 0.16, 0.10
            p_pre = self._world_to_pelvis(st, np.array([min(0.25, hx - 0.11), hy, 0.91]))
            q_pre = self._plan_arm_pose(self.kin.default_q.copy(), "left", p_pre, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_pre, "left", 0.045)
            snap = self._run_interpolated_phase(
                snap, q_cur, q_pre, 0.38, gaze_target_world=np.array([hx, hy, 0.835]), logger=logger, stats=stats
            )

            p_hook = self._world_to_pelvis(self._get_est(snap), np.array([hx + 0.016, hy, 0.835]))
            q_hook = self._plan_arm_pose(q_pre, "left", p_hook, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_hook, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_pre, q_hook, 0.40, logger=logger, stats=stats)

            q_grip = q_hook.copy()
            self._set_gripper(q_grip, "left", 0.010)
            snap = self._run_interpolated_phase(snap, q_hook, q_grip, 0.30, logger=logger, stats=stats)

            p_mid = self._world_to_pelvis(self._get_est(snap), np.array([0.30, 0.31, 0.835]))
            q_mid = self._plan_arm_pose(q_grip, "left", p_mid, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.18)
            self._set_gripper(q_mid, "left", 0.010)
            snap = self._run_interpolated_phase(snap, q_grip, q_mid, 0.42, logger=logger, stats=stats)

            p_swing = self._world_to_pelvis(self._get_est(snap), np.array([0.24, 0.42, 0.835]))
            q_swing = self._plan_arm_pose(q_mid, "left", p_swing, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.26)
            self._set_gripper(q_swing, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_mid, q_swing, 0.42, logger=logger, stats=stats)

            q_rel = q_swing.copy()
            self._set_gripper(q_rel, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_swing, q_rel, 0.24, logger=logger, stats=stats)

            p_up = self._world_to_pelvis(self._get_est(snap), np.array([0.25, 0.32, 0.93]))
            q_up = self._plan_arm_pose(q_rel, "left", p_up, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.08)
            snap = self._run_interpolated_phase(snap, q_rel, q_up, 0.28, logger=logger, stats=stats)
            return self._run_interpolated_phase(snap, q_up, self.kin.default_q.copy(), 0.32, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

    def _close_washer_door(self, snap: HouseholdSnapshot, logger: TelemetryLogger, stats: dict[str, float]) -> HouseholdSnapshot:
        """Approach behind the open washer door leaf ([0.22, +0.43]) and sweep inward across handle to shut cleanly."""
        kp_s, kd_s = self._boost_gains("left")
        try:
            q_cur = snap.robot_obs.q.copy()
            p_hi = self._world_to_pelvis(self._get_est(snap), np.array([0.17, 0.44, 0.93]))
            q_hi = self._plan_arm_pose(self.kin.default_q.copy(), "left", p_hi, R_PALM_FORWARD, waist_pitch=0.10, waist_yaw=0.24)
            self._set_gripper(q_hi, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_cur, q_hi, 0.36, logger=logger, stats=stats)

            p_out = self._world_to_pelvis(self._get_est(snap), np.array([0.17, 0.44, 0.835]))
            q_out = self._plan_arm_pose(q_hi, "left", p_out, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.24)
            self._set_gripper(q_out, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_hi, q_out, 0.36, logger=logger, stats=stats)

            p_mid1 = self._world_to_pelvis(self._get_est(snap), np.array([0.21, 0.35, 0.835]))
            q_mid1 = self._plan_arm_pose(q_out, "left", p_mid1, R_PALM_FORWARD, waist_pitch=0.16, waist_yaw=0.18)
            self._set_gripper(q_mid1, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_out, q_mid1, 0.36, logger=logger, stats=stats)

            p_mid2 = self._world_to_pelvis(self._get_est(snap), np.array([0.27, 0.265, 0.835]))
            q_mid2 = self._plan_arm_pose(q_mid1, "left", p_mid2, R_PALM_FORWARD, waist_pitch=0.16, waist_yaw=0.14)
            self._set_gripper(q_mid2, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_mid1, q_mid2, 0.36, logger=logger, stats=stats)

            p_push = self._world_to_pelvis(self._get_est(snap), np.array([0.35, 0.230, 0.835]))
            q_push = self._plan_arm_pose(q_mid2, "left", p_push, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=0.06)
            self._set_gripper(q_push, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_mid2, q_push, 0.38, logger=logger, stats=stats)

            p_latch = self._world_to_pelvis(self._get_est(snap), np.array([0.410, 0.222, 0.835]))
            q_latch = self._plan_arm_pose(q_push, "left", p_latch, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=0.04)
            self._set_gripper(q_latch, "left", 0.008)
            snap = self._run_interpolated_phase(snap, q_push, q_latch, 0.36, logger=logger, stats=stats)

            p_away = self._world_to_pelvis(self._get_est(snap), np.array([0.31, 0.19, 0.855]))
            q_away = self._plan_arm_pose(q_latch, "left", p_away, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.02)
            snap = self._run_interpolated_phase(snap, q_latch, q_away, 0.28, logger=logger, stats=stats)

            p_ret = self._world_to_pelvis(self._get_est(snap), np.array([0.22, 0.22, 0.92]))
            q_ret = self._plan_arm_pose(q_away, "left", p_ret, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.0)
            snap = self._run_interpolated_phase(snap, q_away, q_ret, 0.28, logger=logger, stats=stats)
            return self._run_interpolated_phase(snap, q_ret, self.kin.default_q.copy(), 0.32, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

    def _open_wardrobe_door(self, snap: HouseholdSnapshot, logger: TelemetryLogger, stats: dict[str, float]) -> HouseholdSnapshot:
        """Swing wardrobe door open (+0.7..+1.3 rad) using right hand on wardrobe_handle [0.356, -0.213, 0.848]."""
        kp_s, kd_s = self._boost_gains("right")
        try:
            q_cur = snap.robot_obs.q.copy()
            wp, wy = 0.16, -0.10
            p_pre = self._world_to_pelvis(self._get_est(snap), np.array([0.25, -0.198, 0.92]))
            q_pre = self._plan_arm_pose(self.kin.default_q.copy(), "right", p_pre, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_pre, "right", 0.045)
            snap = self._run_interpolated_phase(
                snap, q_cur, q_pre, 0.38, gaze_target_world=np.array([0.356, -0.198, 0.848]), logger=logger, stats=stats
            )

            p_hook = self._world_to_pelvis(self._get_est(snap), np.array([0.376, -0.198, 0.848]))
            q_hook = self._plan_arm_pose(q_pre, "right", p_hook, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_hook, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_pre, q_hook, 0.40, logger=logger, stats=stats)

            q_grip = q_hook.copy()
            self._set_gripper(q_grip, "right", 0.010)
            snap = self._run_interpolated_phase(snap, q_hook, q_grip, 0.30, logger=logger, stats=stats)

            p_mid = self._world_to_pelvis(self._get_est(snap), np.array([0.29, -0.250, 0.848]))
            q_mid = self._plan_arm_pose(q_grip, "right", p_mid, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=-0.16)
            self._set_gripper(q_mid, "right", 0.010)
            snap = self._run_interpolated_phase(snap, q_grip, q_mid, 0.42, logger=logger, stats=stats)

            p_swing = self._world_to_pelvis(self._get_est(snap), np.array([0.25, -0.340, 0.848]))
            q_swing = self._plan_arm_pose(q_mid, "right", p_swing, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=-0.22)
            self._set_gripper(q_swing, "right", 0.008)
            snap = self._run_interpolated_phase(snap, q_mid, q_swing, 0.42, logger=logger, stats=stats)

            q_rel = q_swing.copy()
            self._set_gripper(q_rel, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_swing, q_rel, 0.24, logger=logger, stats=stats)

            p_up = self._world_to_pelvis(self._get_est(snap), np.array([0.22, -0.35, 0.94]))
            q_up = self._plan_arm_pose(q_rel, "right", p_up, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=-0.15)
            snap = self._run_interpolated_phase(snap, q_rel, q_up, 0.30, logger=logger, stats=stats)
            return self._run_interpolated_phase(snap, q_up, self.kin.default_q.copy(), 0.32, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

    def _close_wardrobe_door(self, snap: HouseholdSnapshot, logger: TelemetryLogger, stats: dict[str, float]) -> HouseholdSnapshot:
        """Approach strictly outside the wide-open tip ([0.18, -0.39] -> [0.27, -0.38]) and sweep inward to latch."""
        kp_s, kd_s = self._boost_gains("right")
        try:
            q_cur = snap.robot_obs.q.copy()
            p_clear_top = self._world_to_pelvis(self._get_est(snap), np.array([0.22, -0.25, 0.97]))
            q_clear_top = self._plan_arm_pose(q_cur, "right", p_clear_top, R_PALM_FORWARD, waist_pitch=0.06, waist_yaw=-0.10)
            self._set_gripper(q_clear_top, "right", 0.008)
            snap = self._run_interpolated_phase(snap, q_cur, q_clear_top, 0.30, logger=logger, stats=stats)

            p_hi = self._world_to_pelvis(self._get_est(snap), np.array([0.18, -0.40, 0.97]))
            q_hi = self._plan_arm_pose(q_clear_top, "right", p_hi, _rotz(-0.42) @ R_PALM_FORWARD, waist_pitch=0.10, waist_yaw=-0.42)
            self._set_gripper(q_hi, "right", 0.008)
            snap = self._run_interpolated_phase(snap, q_clear_top, q_hi, 0.34, logger=logger, stats=stats)

            p_out = self._world_to_pelvis(self._get_est(snap), np.array([0.18, -0.40, 0.848]))
            q_out = self._plan_arm_pose(q_hi, "right", p_out, _rotz(-0.42) @ R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=-0.42)
            self._set_gripper(q_out, "right", 0.008)
            snap = self._run_interpolated_phase(snap, q_hi, q_out, 0.36, logger=logger, stats=stats)

            p_bk = self._world_to_pelvis(self._get_est(snap), np.array([0.27, -0.38, 0.848]))
            q_bk = self._plan_arm_pose(q_out, "right", p_bk, _rotz(-0.36) @ R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=-0.36)
            snap = self._run_interpolated_phase(snap, q_out, q_bk, 0.36, logger=logger, stats=stats)

            p_mid = self._world_to_pelvis(self._get_est(snap), np.array([0.30, -0.31, 0.848]))
            q_mid = self._plan_arm_pose(q_bk, "right", p_mid, _rotz(-0.24) @ R_PALM_FORWARD, waist_pitch=0.16, waist_yaw=-0.24)
            snap = self._run_interpolated_phase(snap, q_bk, q_mid, 0.40, logger=logger, stats=stats)

            p_push = self._world_to_pelvis(self._get_est(snap), np.array([0.35, -0.21, 0.848]))
            q_push = self._plan_arm_pose(q_mid, "right", p_push, _rotz(-0.10) @ R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=-0.10)
            snap = self._run_interpolated_phase(snap, q_mid, q_push, 0.40, logger=logger, stats=stats)

            p_latch = self._world_to_pelvis(self._get_est(snap), np.array([0.365, -0.195, 0.848]))
            q_latch = self._plan_arm_pose(q_push, "right", p_latch, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=-0.04)
            snap = self._run_interpolated_phase(snap, q_push, q_latch, 0.36, logger=logger, stats=stats)

            p_ret = self._world_to_pelvis(self._get_est(snap), np.array([0.24, -0.22, 0.93]))
            q_ret = self._plan_arm_pose(q_latch, "right", p_ret, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.0)
            snap = self._run_interpolated_phase(snap, q_latch, q_ret, 0.32, logger=logger, stats=stats)
            return self._run_interpolated_phase(snap, q_ret, self.kin.default_q.copy(), 0.34, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

    def _ergonomic_pick_and_lift(
        self,
        snap: HouseholdSnapshot,
        side: str,
        target_world: np.ndarray,
        wy: float,
        wp: float,
        x_bias: float,
        z_off: float,
        logger: TelemetryLogger,
        stats: dict[str, float],
        rot_gr: np.ndarray | None = R_PALM_FORWARD,
    ) -> tuple[HouseholdSnapshot, np.ndarray, float]:
        """Ergonomic cup-pattern grasp: high bench-clearing pre-reach -> descend -> tactile close -> vertical lift."""
        q_cur = snap.robot_obs.q.copy()
        self._set_gripper(q_cur, side, 0.045)
        pre_x = float(np.clip(target_world[0] - 0.14, 0.22, 0.27))
        pre_y = float(np.clip(target_world[1], -0.34, 0.34))
        p_pre_hi = self._world_to_pelvis(self._get_est(snap), np.array([pre_x, pre_y, 0.92]))
        rot_pre = _rotz(wy) @ R_PALM_FORWARD if rot_gr is None else rot_gr
        q_pre_hi = self._plan_arm_pose(self.kin.default_q.copy(), side, p_pre_hi, rot_pre, waist_pitch=0.14, waist_yaw=wy)
        self._set_gripper(q_pre_hi, side, 0.045)
        snap = self._run_interpolated_phase(
            snap, q_cur, q_pre_hi, 0.40, gaze_target_world=target_world, logger=logger, stats=stats
        )

        # Retry only if jaws closed nearly empty (< 0.011 m opening) AND tactile force is < 5 N
        gf = 0.0
        q_cl = q_pre_hi.copy()
        for attempt, xb in enumerate((x_bias, x_bias + 0.007)):
            p_above = self._world_to_pelvis(
                self._get_est(snap),
                np.array([target_world[0] + xb, target_world[1], target_world[2] + z_off + 0.085]),
            )
            q_above = self._plan_arm_pose(q_pre_hi, side, p_above, rot_gr, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_above, side, 0.045)
            snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_above, 0.34, gaze_target_world=target_world, logger=logger, stats=stats)

            p_gr = self._world_to_pelvis(self._get_est(snap), target_world + np.array([xb, 0.0, z_off]))
            q_gr = self._plan_arm_pose(q_above, side, p_gr, rot_gr, waist_pitch=wp, waist_yaw=wy)
            self._set_gripper(q_gr, side, 0.045)
            snap = self._run_interpolated_phase(snap, q_above, q_gr, 0.42, gaze_target_world=target_world, logger=logger, stats=stats)

            q_cl = q_gr.copy()
            self._set_gripper(q_cl, side, 0.002)
            snap = self._run_interpolated_phase(snap, q_gr, q_cl, 0.40, logger=logger, stats=stats)
            gf = snap.left_gripper_force_n if side == "left" else snap.right_gripper_force_n
            grip_w = float(np.mean(snap.robot_obs.q[self.kin.gripper_indices[side]]))
            if gf >= 5.0 or grip_w >= 0.011 or attempt == 1:
                break
            q_re = q_gr.copy()
            self._set_gripper(q_re, side, 0.045)
            snap = self._run_interpolated_phase(snap, q_cl, q_re, 0.25, logger=logger, stats=stats)

        p_up = self._world_to_pelvis(
            self._get_est(snap), np.array([target_world[0] + 0.010, target_world[1], max(0.890, target_world[2] + 0.105)])
        )
        q_up = self._plan_arm_pose(
            q_cl, side, p_up, R_PALM_FORWARD if rot_gr is not None else None, waist_pitch=0.18, waist_yaw=wy
        )
        self._set_gripper(q_up, side, 0.002)
        snap = self._run_interpolated_phase(snap, q_cl, q_up, 0.44, logger=logger, stats=stats)
        return snap, q_up, gf

    def run_wash_and_hang_laundry(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
    ) -> ChoreResult:
        """Load garment into washing machine, close door, spin drum, extract & hang on drying rack."""
        snap = self.reset_or_continue(reset_scene=reset_scene)
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        # 1. Open washing machine door
        snap = self._open_washer_door(snap, logger, stats)
        door_open_rad = abs(float(snap.washer_door_rad))

        # 2. Pick garment for washer bay [0.46, +0.30]
        g_now = snap.garment_pos.copy() if snap.garment_pos is not None else np.array([0.38, 0.13, 0.784])
        kp_s, kd_s = self._boost_gains("left")
        try:
            snap, q_up, _ = self._ergonomic_pick_and_lift(
                snap, "left", g_now, wy=-0.18, wp=0.25, x_bias=0.006, z_off=0.006, logger=logger, stats=stats
            )

            p_in_pre = self._world_to_pelvis(self._get_est(snap), np.array([0.33, 0.30, 0.85]))
            q_in_pre = self._plan_arm_pose(q_up, "left", p_in_pre, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=0.16)
            self._set_gripper(q_in_pre, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_up, q_in_pre, 0.45, logger=logger, stats=stats)

            p_bay = self._world_to_pelvis(self._get_est(snap), np.array([0.465, 0.30, 0.815]))
            q_bay = self._plan_arm_pose(q_in_pre, "left", p_bay, None, waist_pitch=0.26, waist_yaw=0.24)
            self._set_gripper(q_bay, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_in_pre, q_bay, 0.45, logger=logger, stats=stats)

            q_rel = q_bay.copy()
            self._set_gripper(q_rel, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_bay, q_rel, 0.35, logger=logger, stats=stats)
            loaded_x = float(snap.garment_pos[0]) if snap.garment_pos is not None else 0.0
            loaded_y = float(snap.garment_pos[1]) if snap.garment_pos is not None else 0.0

            p_out = self._world_to_pelvis(self._get_est(snap), np.array([0.27, 0.28, 0.86]))
            q_out = self._plan_arm_pose(q_rel, "left", p_out, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.08)
            snap = self._run_interpolated_phase(snap, q_rel, q_out, 0.38, logger=logger, stats=stats)
            snap = self._run_interpolated_phase(snap, q_out, self.kin.default_q.copy(), 0.35, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

        # 3. Close washer door and spin wash drum cycle
        snap = self._close_washer_door(snap, logger, stats)
        drum0 = float(snap.washer_drum_rad)
        snap = self._run_interpolated_phase(
            snap,
            snap.robot_obs.q.copy(),
            self.kin.default_q.copy(),
            1.15,
            drum_spin_vel=8.5,
            gaze_target_world=np.array([0.48, 0.32, 0.83]),
            logger=logger,
            stats=stats,
        )
        drum_spin_rad = abs(float(snap.washer_drum_rad) - drum0)
        # Capture active head camera ego-depth while gazing directly at washer workspace
        _, _, ego_g_pts = self._perceive_zone(
            snap, x_range=(0.30, 0.56), y_range=(0.14, 0.45), z_range=(0.74, 1.05)
        )

        # 4. Ensure washer door is wide open (<= -1.15 rad) flying over door top (z=0.96) then sweeping outward
        if abs(float(snap.washer_door_rad)) < 0.70:
            snap = self._open_washer_door(snap, logger, stats)
        if abs(float(snap.washer_door_rad)) < 1.15:
            kp_d, kd_d = self._boost_gains("left")
            try:
                p_dhi = self._world_to_pelvis(self._get_est(snap), np.array([0.22, 0.24, 0.96]))
                q_dhi = self._plan_arm_pose(self.kin.default_q.copy(), "left", p_dhi, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.08)
                self._set_gripper(q_dhi, "left", 0.008)
                snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_dhi, 0.34, logger=logger, stats=stats)

                p_d1 = self._world_to_pelvis(self._get_est(snap), np.array([0.35, 0.25, 0.845]))
                q_d1 = self._plan_arm_pose(q_dhi, "left", p_d1, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.12)
                snap = self._run_interpolated_phase(snap, q_dhi, q_d1, 0.36, logger=logger, stats=stats)

                p_d2 = self._world_to_pelvis(self._get_est(snap), np.array([0.21, 0.47, 0.840]))
                q_d2 = self._plan_arm_pose(q_d1, "left", p_d2, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.30)
                snap = self._run_interpolated_phase(snap, q_d1, q_d2, 0.42, logger=logger, stats=stats)
                p_dret = self._world_to_pelvis(self._get_est(snap), np.array([0.22, 0.30, 0.95]))
                q_dret = self._plan_arm_pose(q_d2, "left", p_dret, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.08)
                snap = self._run_interpolated_phase(snap, q_d2, q_dret, 0.34, logger=logger, stats=stats)
                snap = self._run_interpolated_phase(snap, q_dret, self.kin.default_q.copy(), 0.32, logger=logger, stats=stats)
            finally:
                self._restore_gains(kp_d, kd_d)
        g_wash = snap.garment_pos.copy() if snap.garment_pos is not None else np.array([0.42, 0.30, 0.784])

        kp_s, kd_s = self._boost_gains("left")
        try:
            y_ext = max(0.280, min(0.355, float(g_wash[1])))
            x_ext = min(0.455, float(g_wash[0]) + 0.022)
            p_pre0 = self._world_to_pelvis(self._get_est(snap), np.array([0.23, 0.22, 0.855]))
            q_pre0 = self._plan_arm_pose(self.kin.default_q.copy(), "left", p_pre0, _rotz(0.08) @ R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.08)
            self._set_gripper(q_pre0, "left", 0.044)
            snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_pre0, 0.32, logger=logger, stats=stats)

            p_abv_e = self._world_to_pelvis(self._get_est(snap), np.array([x_ext, y_ext, 0.848]))
            q_abv_e = self._plan_arm_pose(q_pre0, "left", p_abv_e, None, waist_pitch=0.26, waist_yaw=0.24)
            self._set_gripper(q_abv_e, "left", 0.044)
            snap = self._run_interpolated_phase(snap, q_pre0, q_abv_e, 0.34, com_x_offset_m=0.024, logger=logger, stats=stats)

            p_gr_e = self._world_to_pelvis(self._get_est(snap), np.array([x_ext, y_ext, 0.756]))
            q_gr_e = self._plan_arm_pose(q_abv_e, "left", p_gr_e, None, waist_pitch=0.40, waist_yaw=0.24)
            self._set_gripper(q_gr_e, "left", 0.044)
            snap = self._run_interpolated_phase(snap, q_abv_e, q_gr_e, 0.38, com_x_offset_m=0.030, logger=logger, stats=stats)

            q_cl_e = q_gr_e.copy()
            self._set_gripper(q_cl_e, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_gr_e, q_cl_e, 0.38, com_x_offset_m=0.030, logger=logger, stats=stats)

            p_lift_e = self._world_to_pelvis(self._get_est(snap), np.array([min(0.450, x_ext - 0.005), y_ext, 0.822]))
            q_ext_up = self._plan_arm_pose(q_cl_e, "left", p_lift_e, None, waist_pitch=0.28, waist_yaw=0.22)
            self._set_gripper(q_ext_up, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_cl_e, q_ext_up, 0.34, com_x_offset_m=0.020, logger=logger, stats=stats)

            p_clr1 = self._world_to_pelvis(self._get_est(snap), np.array([0.30, 0.270, 0.835]))
            q_clr1 = self._plan_arm_pose(q_ext_up, "left", p_clr1, None, waist_pitch=0.20, waist_yaw=0.14)
            self._set_gripper(q_clr1, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_ext_up, q_clr1, 0.38, logger=logger, stats=stats)

            p_clr = self._world_to_pelvis(self._get_est(snap), np.array([0.23, 0.215, 0.870]))
            q_clr = self._plan_arm_pose(q_clr1, "left", p_clr, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.04)
            self._set_gripper(q_clr, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_clr1, q_clr, 0.36, logger=logger, stats=stats)

            p_high = self._world_to_pelvis(self._get_est(snap), np.array([0.24, 0.31, 1.03]))
            q_high = self._plan_arm_pose(q_clr, "left", p_high, R_PALM_FORWARD, waist_pitch=0.06, waist_yaw=0.10)
            self._set_gripper(q_high, "left", 0.002)
            snap = self._run_interpolated_phase(
                snap, q_clr, q_high, 0.42, gaze_target_world=np.array([0.40, 0.32, 0.96]), logger=logger, stats=stats
            )

            p_above_rack = self._world_to_pelvis(self._get_est(snap), np.array([0.41, 0.32, 1.03]))
            q_above_rack = self._plan_arm_pose(q_high, "left", p_above_rack, R_PALM_FORWARD, waist_pitch=0.10, waist_yaw=0.12)
            self._set_gripper(q_above_rack, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_high, q_above_rack, 0.40, logger=logger, stats=stats)

            p_hang = self._world_to_pelvis(self._get_est(snap), np.array([0.41, 0.32, 0.985]))
            q_hang = self._plan_arm_pose(q_above_rack, "left", p_hang, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.12)
            self._set_gripper(q_hang, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_above_rack, q_hang, 0.36, logger=logger, stats=stats)

            q_drop = q_hang.copy()
            self._set_gripper(q_drop, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_hang, q_drop, 0.35, logger=logger, stats=stats)

            p_back = self._world_to_pelvis(self._get_est(snap), np.array([0.26, 0.32, 1.01]))
            q_back = self._plan_arm_pose(q_drop, "left", p_back, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.0)
            snap = self._run_interpolated_phase(snap, q_drop, q_back, 0.38, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

        hang_z = float(snap.garment_pos[2]) if snap.garment_pos is not None else 0.0
        if snap.garment_pos is not None:
            self.memory.remember(
                "laundry_garment",
                "clothing",
                "drying_rack",
                snap.garment_pos.tolist(),
                stored_at_s=snap.time_s,
                notes="Hung on drying rack after wash cycle",
            )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Preset: Wash Cycle & Hang on Drying Rack")

        ok = (
            door_open_rad >= 0.60
            and loaded_x >= 0.405
            and loaded_y >= 0.21
            and drum_spin_rad >= 4.0
            and hang_z >= 0.945
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="wash_and_hang_laundry",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "washer_door_open_rad": round(door_open_rad, 3),
                "washer_loaded_x_m": round(loaded_x, 4),
                "washer_loaded_y_m": round(loaded_y, 4),
                "drum_spin_rad": round(drum_spin_rad, 2),
                "rack_hang_z_m": round(hang_z, 4),
                "ego_perception_pts": int(ego_g_pts),
            },
        )

    def run_iron_garment(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
    ) -> ChoreResult:
        """Grasp steam iron from silicone rest pad [0.428, -0.098], glide pressing strokes over garment, and park iron."""
        snap = self.reset_or_continue(reset_scene=reset_scene)
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        _, ego_i, _ = self._perceive_zone(
            snap, x_range=(0.32, 0.52), y_range=(-0.20, -0.01), gaze_yaw=-0.20
        )
        iron0 = snap.iron_pos.copy() if snap.iron_pos is not None else np.array([0.428, -0.098, 0.774])
        garment0 = snap.garment_pos.copy() if snap.garment_pos is not None else np.array([0.38, 0.13, 0.784])

        kp_s, kd_s = self._boost_gains()
        iron_grip_f = 0.0
        iron_travel_over_garment = 0.0
        wy_i, xb_i, yb_i = 0.14, 0.003, -0.005
        try:
            q_cur = snap.robot_obs.q.copy()
            self._set_gripper(q_cur, "right", 0.045)
            p_hi = self._world_to_pelvis(self._get_est(snap), np.array([0.24, -0.09, 0.93]))
            q_hi = self._plan_arm_pose(self.kin.default_q.copy(), "right", p_hi, _rotz(wy_i) @ R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=wy_i)
            self._set_gripper(q_hi, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_cur, q_hi, 0.36, logger=logger, stats=stats)

            p_abv = self._world_to_pelvis(self._get_est(snap), np.array([float(iron0[0]) + xb_i, float(iron0[1]) + yb_i, 0.865]))
            q_abv = self._plan_arm_pose(q_hi, "right", p_abv, None, waist_pitch=0.24, waist_yaw=wy_i)
            self._set_gripper(q_abv, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_hi, q_abv, 0.34, logger=logger, stats=stats)

            p_gr = self._world_to_pelvis(self._get_est(snap), np.array([float(iron0[0]) + xb_i, float(iron0[1]) + yb_i, 0.764]))
            q_gr = self._plan_arm_pose(q_abv, "right", p_gr, None, waist_pitch=0.26, waist_yaw=wy_i)
            self._set_gripper(q_gr, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_abv, q_gr, 0.42, logger=logger, stats=stats)

            q_cl = q_gr.copy()
            self._set_gripper(q_cl, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_gr, q_cl, 0.40, logger=logger, stats=stats)
            iron_grip_f = float(snap.right_gripper_force_n)

            p_up = self._world_to_pelvis(self._get_est(snap), np.array([float(iron0[0]) + xb_i, float(iron0[1]) + yb_i, 0.880]))
            q_lift_i = self._plan_arm_pose(q_cl, "right", p_up, None, waist_pitch=0.18, waist_yaw=wy_i)
            self._set_gripper(q_lift_i, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_cl, q_lift_i, 0.42, logger=logger, stats=stats)
            iron_grip_f = max(iron_grip_f, float(snap.right_gripper_force_n))

            # Left hand steadies outer edge of garment cleanly above board
            p_hold = self._world_to_pelvis(self._get_est(snap), np.array([garment0[0] + 0.02, garment0[1] + 0.06, 0.85]))
            q_steady = self._plan_arm_pose(q_lift_i, "left", p_hold, R_PALM_FORWARD, waist_pitch=0.20, waist_yaw=0.18)
            self._set_gripper(q_steady, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_lift_i, q_steady, 0.36, gaze_target_world=garment0, logger=logger, stats=stats)

            # Glide pressing strokes over garment [0.38, +0.13] with waist yaw turning smoothly leftward (+0.32..+0.42)
            p_st1 = self._world_to_pelvis(self._get_est(snap), garment0 + np.array([0.025, -0.02, 0.065]))
            q_st1 = self._plan_arm_pose(q_steady, "right", p_st1, None, waist_pitch=0.24, waist_yaw=0.34)
            self._set_gripper(q_st1, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_steady, q_st1, 0.45, gaze_target_world=garment0, logger=logger, stats=stats)
            pos_pass_start = snap.iron_pos.copy() if snap.iron_pos is not None else garment0.copy()

            p_st2 = self._world_to_pelvis(self._get_est(snap), garment0 + np.array([0.055, 0.045, 0.065]))
            q_st2 = self._plan_arm_pose(q_st1, "right", p_st2, None, waist_pitch=0.26, waist_yaw=0.42)
            self._set_gripper(q_st2, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_st1, q_st2, 0.50, gaze_target_world=garment0, logger=logger, stats=stats)
            pos_pass_mid = snap.iron_pos.copy() if snap.iron_pos is not None else garment0.copy()

            p_st3 = self._world_to_pelvis(self._get_est(snap), garment0 + np.array([0.015, -0.015, 0.068]))
            q_st3 = self._plan_arm_pose(q_st2, "right", p_st3, None, waist_pitch=0.24, waist_yaw=0.30)
            self._set_gripper(q_st3, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_st2, q_st3, 0.46, logger=logger, stats=stats)
            pos_pass_end = snap.iron_pos.copy() if snap.iron_pos is not None else garment0.copy()
            iron_travel_over_garment = float(
                np.linalg.norm(pos_pass_mid[:2] - pos_pass_start[:2]) + np.linalg.norm(pos_pass_end[:2] - pos_pass_mid[:2])
            )

            # Park steam iron gently back on silicone pad [0.38, -0.065]
            p_park_up = self._world_to_pelvis(self._get_est(snap), iron0 + np.array([xb_i, yb_i, 0.115]))
            q_park_up = self._plan_arm_pose(q_st3, "right", p_park_up, None, waist_pitch=0.18, waist_yaw=wy_i)
            self._set_gripper(q_park_up, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_st3, q_park_up, 0.45, logger=logger, stats=stats)

            p_park = self._world_to_pelvis(self._get_est(snap), iron0 + np.array([xb_i, yb_i, 0.018]))
            q_park = self._plan_arm_pose(q_park_up, "right", p_park, None, waist_pitch=0.22, waist_yaw=wy_i)
            self._set_gripper(q_park, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_park_up, q_park, 0.40, logger=logger, stats=stats)

            q_open = q_park.copy()
            self._set_gripper(q_open, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_park, q_open, 0.30, logger=logger, stats=stats)

            p_clr = self._world_to_pelvis(self._get_est(snap), np.array([0.26, -0.09, 0.92]))
            q_clr = self._plan_arm_pose(q_open, "right", p_clr, R_PALM_FORWARD, waist_pitch=0.10, waist_yaw=0.0)
            snap = self._run_interpolated_phase(snap, q_open, q_clr, 0.36, logger=logger, stats=stats)
            snap = self._run_interpolated_phase(snap, q_clr, self.kin.default_q.copy(), 0.34, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

        if snap.garment_pos is not None:
            self.memory.remember(
                "laundry_garment",
                "clothing",
                "ironing_board",
                snap.garment_pos.tolist(),
                stored_at_s=snap.time_s,
                notes="Pressed cleanly on ironing board",
            )

        iron_parked_z = float(snap.iron_pos[2]) if snap.iron_pos is not None else 0.0
        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Preset: Closed-Loop Garment Ironing")

        ok = (
            iron_grip_f >= 5.0
            and iron_travel_over_garment >= 0.06
            and iron_parked_z >= 0.76
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="iron_garment",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "iron_grip_n": round(iron_grip_f, 2),
                "iron_stroke_m": round(iron_travel_over_garment, 4),
                "iron_parked_z_m": round(iron_parked_z, 4),
            },
        )

    def run_fold_and_store_wardrobe(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
    ) -> ChoreResult:
        """Fold garment to center staging, open hinged wardrobe, store clothes inside, close door & save memory."""
        snap = self.reset_or_continue(reset_scene=reset_scene)
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        garment0 = snap.garment_pos.copy() if snap.garment_pos is not None else np.array([0.38, 0.13, 0.784])

        # 1. Left hand picks garment -> [0.382, +0.03, 0.90] -> 3-DoF position-only transit to [0.415, -0.02, 0.855 -> 0.818]
        kp_ls, kd_ls = self._boost_gains("left")
        try:
            snap, q_up_l, _ = self._ergonomic_pick_and_lift(
                snap, "left", garment0, wy=-0.18, wp=0.25, x_bias=0.006, z_off=0.006, logger=logger, stats=stats
            )
            p_ab = self._world_to_pelvis(self._get_est(snap), np.array([0.382, 0.03, 0.90]))
            q_ab = self._plan_arm_pose(self.kin.default_q.copy(), "left", p_ab, R_PALM_FORWARD, waist_pitch=0.20, waist_yaw=-0.34)
            self._set_gripper(q_ab, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_up_l, q_ab, 0.42, logger=logger, stats=stats)

            p_ab2 = self._world_to_pelvis(self._get_est(snap), np.array([0.395, -0.008, 0.855]))
            q_ab2 = self._plan_arm_pose(q_ab, "left", p_ab2, None, waist_pitch=0.22, waist_yaw=-0.38)
            self._set_gripper(q_ab2, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_ab, q_ab2, 0.38, logger=logger, stats=stats)

            p_fold_dn = self._world_to_pelvis(self._get_est(snap), np.array([0.395, -0.008, 0.818]))
            q_fold = self._plan_arm_pose(q_ab2, "left", p_fold_dn, None, waist_pitch=0.22, waist_yaw=-0.38)
            self._set_gripper(q_fold, "left", 0.002)
            snap = self._run_interpolated_phase(snap, q_ab2, q_fold, 0.36, logger=logger, stats=stats)

            q_drop_l = q_fold.copy()
            self._set_gripper(q_drop_l, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_fold, q_drop_l, 0.28, logger=logger, stats=stats)

            p_clr_up = self._world_to_pelvis(self._get_est(snap), np.array([0.40, 0.02, 0.92]))
            q_clr_up = self._plan_arm_pose(q_drop_l, "left", p_clr_up, None, waist_pitch=0.16, waist_yaw=-0.22)
            self._set_gripper(q_clr_up, "left", 0.045)
            snap = self._run_interpolated_phase(snap, q_drop_l, q_clr_up, 0.34, logger=logger, stats=stats)

            p_ret_l = self._world_to_pelvis(self._get_est(snap), np.array([0.24, 0.20, 0.93]))
            q_ret_l = self._plan_arm_pose(q_clr_up, "left", p_ret_l, R_PALM_FORWARD, waist_pitch=0.08, waist_yaw=0.0)
            snap = self._run_interpolated_phase(snap, q_clr_up, q_ret_l, 0.34, logger=logger, stats=stats)
            snap = self._run_interpolated_phase(snap, q_ret_l, self.kin.default_q.copy(), 0.32, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_ls, kd_ls)

        # 2. Swing wardrobe door wide open (+0.9..+1.1 rad)
        snap = self._open_wardrobe_door(snap, logger, stats)
        door_open_rad = abs(float(snap.wardrobe_door_rad))

        # 3. Pick folded garment cleanly from midline clear of iron & place inside wardrobe center (0.445, -0.250, 0.815)
        g_now = snap.garment_pos.copy() if snap.garment_pos is not None else np.array([0.39, -0.008, 0.784])
        kp_s, kd_s = self._boost_gains("right")
        try:
            wy_pick = 0.36
            p_r1 = self._world_to_pelvis(self._get_est(snap), np.array([0.25, -0.02, 0.92]))
            q_r1 = self._plan_arm_pose(self.kin.default_q.copy(), "right", p_r1, _rotz(wy_pick) @ R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=wy_pick)
            self._set_gripper(q_r1, "right", 0.045)
            snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_r1, 0.36, logger=logger, stats=stats)

            tgt_g = g_now + np.array([0.008, -0.003, -0.015])
            p_r2 = self._world_to_pelvis(self._get_est(snap), tgt_g + np.array([0.0, 0.0, 0.08]))
            q_r2 = self._plan_arm_pose(q_r1, "right", p_r2, None, waist_pitch=0.25, waist_yaw=wy_pick)
            self._set_gripper(q_r2, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_r1, q_r2, 0.34, logger=logger, stats=stats)

            p_r3 = self._world_to_pelvis(self._get_est(snap), tgt_g)
            q_r3 = self._plan_arm_pose(q_r2, "right", p_r3, None, waist_pitch=0.26, waist_yaw=wy_pick)
            self._set_gripper(q_r3, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_r2, q_r3, 0.42, logger=logger, stats=stats)

            q_cl_r = q_r3.copy()
            self._set_gripper(q_cl_r, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_r3, q_cl_r, 0.40, logger=logger, stats=stats)

            p_up_r = self._world_to_pelvis(self._get_est(snap), np.array([float(g_now[0]), float(g_now[1]), 0.90]))
            q_up_r = self._plan_arm_pose(q_cl_r, "right", p_up_r, None, waist_pitch=0.16, waist_yaw=wy_pick)
            self._set_gripper(q_up_r, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_cl_r, q_up_r, 0.42, logger=logger, stats=stats)

            p_hi_r = self._world_to_pelvis(self._get_est(snap), np.array([0.32, -0.11, 0.92]))
            q_hi_r = self._plan_arm_pose(q_up_r, "right", p_hi_r, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=0.0)
            self._set_gripper(q_hi_r, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_up_r, q_hi_r, 0.42, logger=logger, stats=stats)

            p_front = self._world_to_pelvis(self._get_est(snap), np.array([0.29, -0.250, 0.855]))
            q_front = self._plan_arm_pose(q_hi_r, "right", p_front, R_PALM_FORWARD, waist_pitch=0.20, waist_yaw=-0.12)
            self._set_gripper(q_front, "right", 0.002)
            snap = self._run_interpolated_phase(
                snap, q_hi_r, q_front, 0.42, gaze_target_world=np.array([0.440, -0.250, 0.81]), logger=logger, stats=stats
            )

            p_in = self._world_to_pelvis(self._get_est(snap), np.array([0.402, -0.250, 0.815]))
            q_in = self._plan_arm_pose(q_front, "right", p_in, R_PALM_FORWARD, waist_pitch=0.22, waist_yaw=-0.14)
            self._set_gripper(q_in, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_front, q_in, 0.45, logger=logger, stats=stats)

            q_rel = q_in.copy()
            self._set_gripper(q_rel, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_in, q_rel, 0.35, logger=logger, stats=stats)

            # Lift straight UP above garment inside shelf BEFORE pulling hand outward (zero drag-out!)
            p_lift_rel = self._world_to_pelvis(self._get_est(snap), np.array([0.402, -0.250, 0.880]))
            q_lift_rel = self._plan_arm_pose(q_rel, "right", p_lift_rel, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=-0.14)
            self._set_gripper(q_lift_rel, "right", 0.045)
            snap = self._run_interpolated_phase(snap, q_rel, q_lift_rel, 0.30, logger=logger, stats=stats)

            p_clr = self._world_to_pelvis(self._get_est(snap), np.array([0.27, -0.250, 0.880]))
            q_clr = self._plan_arm_pose(q_lift_rel, "right", p_clr, R_PALM_FORWARD, waist_pitch=0.14, waist_yaw=-0.08)
            snap = self._run_interpolated_phase(snap, q_lift_rel, q_clr, 0.36, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

        # 4. Close wardrobe door & store exact placements in SpatialMemory
        snap = self._close_wardrobe_door(snap, logger, stats)
        g_stored = snap.garment_pos.copy() if snap.garment_pos is not None else np.zeros(3)
        self.memory.remember(
            item_name="laundry_garment",
            category="clothing",
            location_id="wardrobe_shelf",
            world_pos=g_stored.tolist(),
            door_joint="wardrobe_door_hinge",
            stored_at_s=snap.time_s,
            notes="Folded shirt stored inside wardrobe behind hinged door",
        )
        if snap.utility_item_pos is not None:
            self.memory.remember(
                item_name="utility_item",
                category="item",
                location_id="right_organizer_shelf",
                world_pos=snap.utility_item_pos.tolist(),
                door_joint=None,
                stored_at_s=snap.time_s,
                notes="Household organizer thermos stored on right shelf",
            )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Preset: Fold & Store in Wardrobe")

        ok = (
            door_open_rad >= 0.60
            and float(g_stored[0]) >= 0.405
            and float(g_stored[1]) <= -0.195
            and float(g_stored[2]) >= 0.76
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="fold_and_store_wardrobe",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "wardrobe_door_open_rad": round(door_open_rad, 3),
                "stored_x_m": round(float(g_stored[0]), 4),
                "stored_y_m": round(float(g_stored[1]), 4),
                "memory_entries": float(len(self.memory.all_records())),
            },
        )

    def run_fetch_remembered_item(
        self,
        item_query: str = "laundry_garment",
        plot_path: Path | None = None,
        reset_scene: bool = False,
    ) -> ChoreResult:
        """Recall remembered cabinet/shelf pose for clothing or item, open door if needed, retrieve & deliver."""
        canon = canonical_item_name(item_query)
        entry = self.memory.recall(canon)
        if entry is None:
            self.run_fold_and_store_wardrobe(reset_scene=True)
            entry = self.memory.recall(canon)
            snap = self.reset_or_continue(reset_scene=False)
        else:
            snap = self.reset_or_continue(reset_scene=reset_scene)

        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        if entry is None:
            return ChoreResult(
                chore_name="fetch_remembered_item",
                success=False,
                duration_s=0.0,
                min_pelvis_z_m=stats["min_pelvis_z_m"],
                max_tilt_deg=0.0,
                metrics={"memory_hit": 0.0},
            )

        target_mem = np.array(entry.world_pos, dtype=np.float64)
        if entry.door_joint == "wardrobe_door_hinge" and abs(float(snap.wardrobe_door_rad)) < 0.70:
            snap = self._open_wardrobe_door(snap, logger, stats)
        elif entry.item_name != "laundry_garment" and abs(float(snap.wardrobe_door_rad)) > 0.40:
            snap = self._close_wardrobe_door(snap, logger, stats)

        kp_s, kd_s = self._boost_gains("right")
        try:
            if entry.item_name == "laundry_garment":
                # Mirror the proven wardrobe doorway kinematics (y=-0.250, R_PALM_FORWARD, wy=-0.14) using SpatialMemory pose
                y_door = -0.226
                x_reach = min(0.458, float(target_mem[0]) + 0.008)
                p_hi = self._world_to_pelvis(self._get_est(snap), np.array([0.25, -0.18, 0.93]))
                q_hi = self._plan_arm_pose(self.kin.default_q.copy(), "right", p_hi, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=-0.10)
                self._set_gripper(q_hi, "right", 0.036)
                snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_hi, 0.36, logger=logger, stats=stats)

                p_ent = self._world_to_pelvis(self._get_est(snap), np.array([0.34, y_door, 0.855]))
                q_ent = self._plan_arm_pose(q_hi, "right", p_ent, R_PALM_FORWARD, waist_pitch=0.20, waist_yaw=-0.12)
                self._set_gripper(q_ent, "right", 0.036)
                snap = self._run_interpolated_phase(snap, q_hi, q_ent, 0.38, logger=logger, stats=stats)

                p_abv = self._world_to_pelvis(self._get_est(snap), np.array([x_reach, float(target_mem[1]), 0.850]))
                q_abv = self._plan_arm_pose(q_ent, "right", p_abv, None, waist_pitch=0.26, waist_yaw=-0.14)
                self._set_gripper(q_abv, "right", 0.036)
                snap = self._run_interpolated_phase(snap, q_ent, q_abv, 0.34, logger=logger, stats=stats)

                p_gr = self._world_to_pelvis(self._get_est(snap), np.array([x_reach, float(target_mem[1]), float(target_mem[2]) - 0.022]))
                q_gr = self._plan_arm_pose(q_abv, "right", p_gr, None, waist_pitch=0.38, waist_yaw=-0.14)
                self._set_gripper(q_gr, "right", 0.036)
                snap = self._run_interpolated_phase(snap, q_abv, q_gr, 0.40, com_x_offset_m=0.020, logger=logger, stats=stats)

                q_cl = q_gr.copy()
                self._set_gripper(q_cl, "right", 0.002)
                snap = self._run_interpolated_phase(snap, q_gr, q_cl, 0.40, com_x_offset_m=0.020, logger=logger, stats=stats)

                p_lift = self._world_to_pelvis(self._get_est(snap), np.array([min(0.445, x_reach - 0.010), y_door, 0.818]))
                q_lift = self._plan_arm_pose(q_cl, "right", p_lift, None, waist_pitch=0.30, waist_yaw=-0.14)
                self._set_gripper(q_lift, "right", 0.002)
                snap = self._run_interpolated_phase(snap, q_cl, q_lift, 0.34, logger=logger, stats=stats)

                p_pull = self._world_to_pelvis(self._get_est(snap), np.array([0.27, y_door, 0.830]))
                q_out = self._plan_arm_pose(q_lift, "right", p_pull, R_PALM_FORWARD, waist_pitch=0.18, waist_yaw=-0.08)
                self._set_gripper(q_out, "right", 0.002)
                snap = self._run_interpolated_phase(snap, q_lift, q_out, 0.42, logger=logger, stats=stats)
            else:
                st_cur = self._get_est(snap)
                wy_reach = float(np.clip((target_mem[1] + 0.19) * 0.9 - float(st_cur.rpy[2]), -0.45, -0.06))
                snap, q_out, _ = self._ergonomic_pick_and_lift(
                    snap, "right", target_mem, wy=wy_reach, wp=0.25, x_bias=0.008, z_off=0.006, logger=logger, stats=stats, rot_gr=None
                )

            handover_w = np.array([0.32, -0.14, 0.955])
            p_deliv = self._world_to_pelvis(self._get_est(snap), handover_w)
            q_deliv = self._plan_arm_pose(q_out, "right", p_deliv, R_PALM_FORWARD, waist_pitch=0.12, waist_yaw=0.06)
            self._set_gripper(q_deliv, "right", 0.002)
            snap = self._run_interpolated_phase(snap, q_out, q_deliv, 0.48, gaze_target_world=handover_w, logger=logger, stats=stats)
        finally:
            self._restore_gains(kp_s, kd_s)

        if entry.item_name == "utility_item" and snap.utility_item_pos is not None:
            actual_pos = snap.utility_item_pos.copy()
        elif snap.garment_pos is not None:
            actual_pos = snap.garment_pos.copy()
        else:
            actual_pos = np.zeros(3)

        disp_m = float(np.linalg.norm(actual_pos - target_mem))
        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title=f"Preset: Spatial Memory Fetch ({entry.item_name})")

        ok = (
            disp_m >= 0.12
            and float(actual_pos[2]) >= 0.84
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="fetch_remembered_item",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "memory_hit": 1.0,
                "delivery_displacement_m": round(disp_m, 4),
                "handover_z_m": round(float(actual_pos[2]), 4),
            },
        )


    def run_home_walk_and_laundry(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
        start_x_m: float = -0.95,
    ) -> ChoreResult:
        """Walk through corridor via closed-loop SE(2) DCM gait, then load washer, spin drum & hang laundry."""
        if reset_scene:
            snap = self.env.reset(pelvis_x_offset=start_x_m)
            o = snap.robot_obs
            self.est.reset(
                init_z=float(o.pelvis_pos[2]),
                init_rpy=o.pelvis_rpy,
                init_xy=(float(o.pelvis_pos[0]), float(o.pelvis_pos[1])),
            )
            self.hal._last_obs = o
            self.hal.safety.reset_estop()
            self.hal.safety.temps_c.fill(self.hal.safety.cfg.ambient_temp_c)
            self.hal.safety.heartbeat(float(o.time_s))
            self._get_est(snap)
        else:
            snap = self.reset_or_continue(reset_scene=False)

        t_start = snap.time_s
        x0 = float(snap.robot_obs.pelvis_pos[0])
        y0 = float(snap.robot_obs.pelvis_pos[1])
        self.gait.reset(init_yaw_rad=float(snap.robot_obs.pelvis_rpy[2]))
        nav_dock = SE2WaypointNavigator(pos_tol_m=0.012, yaw_tol_rad=float(np.radians(1.0)))
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}
        logger = TelemetryLogger()

        t_walk0 = snap.robot_obs.time_s
        walk_steps = int(round(12.0 / self.env.engine.dt))
        for k in range(walk_steps):
            o = snap.robot_obs
            st = self._get_est(snap)
            (vx, vy, wz), reached = nav_dock.compute_velocity_command(st, -0.008, -0.042, float(np.radians(1.2)))
            if reached and k > int(round(1.0 / self.env.engine.dt)):
                break
            qc, dqc, kp, kd, tff = self.gait.step(
                o.time_s - t_walk0,
                o.q,
                o.dq,
                o.imu_gyro,
                st,
                vx_cmd=vx,
                vy_cmd=vy,
                wz_cmd=wz,
            )
            snap = self._step_via_safety(qc, dqc, kp, kd, tff)
            tilt = float(np.degrees(max(abs(snap.robot_obs.pelvis_rpy[0]), abs(snap.robot_obs.pelvis_rpy[1]))))
            stats["max_tilt_deg"] = max(stats["max_tilt_deg"], tilt)
            stats["min_pelvis_z_m"] = min(stats["min_pelvis_z_m"], float(snap.robot_obs.pelvis_pos[2]))
            if k % self.env.engine.decimation == 0:
                o2 = snap.robot_obs
                logger.log(
                    o2.time_s, o2.com_pos, o2.pelvis_pos, o2.pelvis_rpy,
                    o2.q, o2.dq, o2.tau_applied, self.env.engine.torque_limits,
                    o2.left_grf_z, o2.right_grf_z,
                )
            if self.hal.safety.estopped:
                break

        walk_dist_m = float(np.hypot(snap.robot_obs.pelvis_pos[0] - x0, snap.robot_obs.pelvis_pos[1] - y0))
        # Settle upright at utility station & refine XY estimate from head ego-depth perception before laundry cycle
        q_gaze = self.kin.default_q.copy()
        q_gaze[self.kin.jidx["neck_pitch"]] = 0.54
        snap = self._run_interpolated_phase(snap, snap.robot_obs.q.copy(), q_gaze, 0.70, logger=logger, stats=stats)
        df = self.camera.capture(self.env.engine.data, add_noise=False)
        st_cur = self._get_est(snap)
        _, pts_w = self.perception.frame_to_world_points(df, snap.robot_obs.q, st_cur)
        dx_vis = 0.0
        dy_vis = 0.0
        if len(pts_w) > 0:
            w_pts = pts_w[
                (pts_w[:, 2] > 0.78) & (pts_w[:, 2] < 0.94)
                & (pts_w[:, 0] > 0.34) & (pts_w[:, 0] < 0.56)
                & (pts_w[:, 1] > 0.17) & (pts_w[:, 1] < 0.45)
            ]
            if len(w_pts) >= 12:
                dx_vis = float(np.clip(0.3794 - float(np.percentile(w_pts[:, 0], 5)), -0.04, 0.04))
                dy_vis = float(np.clip(0.2177 - float(np.percentile(w_pts[:, 1], 5)), -0.04, 0.04))
        o_cur = snap.robot_obs
        self.est.reset(
            init_z=float(o_cur.pelvis_pos[2]),
            init_rpy=o_cur.pelvis_rpy,
            init_xy=(float(st_cur.pelvis_pos[0] + dx_vis), float(st_cur.pelvis_pos[1] + dy_vis)),
        )
        self._get_est(snap)
        self._hold_yaw_rad = None
        wash_res = self.run_wash_and_hang_laundry(plot_path=None, reset_scene=False)
        total_dur_s = float(self.env.engine.data.time) - t_start
        max_tilt = max(stats["max_tilt_deg"], wash_res.max_tilt_deg)
        min_pz = min(stats["min_pelvis_z_m"], wash_res.min_pelvis_z_m)
        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Home Tour: Corridor Walk + Wash & Hang Laundry")
        ok = (
            walk_dist_m >= 0.70
            and wash_res.success
            and max_tilt < 15.0
            and min_pz > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="home_walk_and_laundry",
            success=ok,
            duration_s=total_dur_s,
            min_pelvis_z_m=min_pz,
            max_tilt_deg=max_tilt,
            metrics={
                "corridor_walk_m": round(walk_dist_m, 4),
                **wash_res.metrics,
                "ego_perception_pts": int(len(pts_w)),
            },
        )


def _ensure_laundry_exec(ex: Any) -> LaundryWardrobeExecutor:
    if isinstance(ex, LaundryWardrobeExecutor):
        return ex
    mem = getattr(ex, "spatial_memory", None)
    return LaundryWardrobeExecutor(memory=mem)


@register_chore("wash_and_hang_laundry", "Load garment into washing machine, close door, spin drum, extract & hang on drying rack.")
def _chore_wash_and_hang(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_laundry_exec(ex).run_wash_and_hang_laundry(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("iron_garment", "Grasp steam iron from silicone pad, glide pressing passes over garment, and park iron safely.")
def _chore_iron_garment(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_laundry_exec(ex).run_iron_garment(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("fold_and_store_wardrobe", "Fold garment bimanually, open hinged wardrobe, store clothes inside, close door & save spatial memory.")
def _chore_fold_store(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_laundry_exec(ex).run_fold_and_store_wardrobe(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("fetch_remembered_item", "Query spatial memory to open closet/shelf and retrieve remembered clothes or household items.")
def _chore_fetch_memory(ex: Any, plot_path: Path | None = None, reset_scene: bool = False, item: str = "laundry_garment") -> ChoreResult:
    return _ensure_laundry_exec(ex).run_fetch_remembered_item(item_query=item, plot_path=plot_path, reset_scene=reset_scene)


@register_chore("home_walk_and_laundry", "Walk down apartment corridor via SE(2) DCM navigation, load washer, spin drum & hang laundry.")
def _chore_home_walk_laundry(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_laundry_exec(ex).run_home_walk_and_laundry(plot_path=plot_path, reset_scene=reset_scene)
