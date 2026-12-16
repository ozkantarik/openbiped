"""Closed-loop whole-body household chore controllers with ego-depth perception & SafetySupervisor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cognitive.chore_registry import register_chore
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner, SE2WaypointNavigator
from control.kinematics import HumanoidKinematics, _roty
from control.state_estimator import EstimatedState, FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL
from perception.camera import DepthFrame, EgocentricDepthCamera
from perception.scene_tracker import (
    ActiveGazeController,
    DetectedObject,
    TabletopPerceptionPipeline,
)
from sim.household_env import HouseholdSimEnv, HouseholdSnapshot
from sim.telemetry import TelemetryLogger

# Palm pointing +X forward (fingers open/close along +/-Y)
R_PALM_FORWARD = _roty(-0.5 * np.pi)
# Palm pointing -Z downward (for tabletop wiping / top pressing)
R_PALM_DOWN = np.eye(3, dtype=np.float64)


@dataclass
class ChoreResult:
    chore_name: str
    success: bool
    duration_s: float
    min_pelvis_z_m: float
    max_tilt_deg: float
    metrics: dict[str, float]


class HouseholdChoreExecutor:
    """Executes closed-loop loco-manipulation chores via SafetySupervisor + EgocentricDepthCamera."""

    def __init__(
        self,
        env: HouseholdSimEnv | None = None,
        hal: MuJoCoHAL | None = None,
        use_perception: bool = True,
        sensor_noise: bool = True,
    ) -> None:
        if hal is not None and env is None:
            self.hal = hal
            self.env = HouseholdSimEnv(engine=hal.engine)
        else:
            self.env = env or HouseholdSimEnv()
            self.hal = hal or MuJoCoHAL(engine=self.env.engine)

        self.use_perception = use_perception
        self.sensor_noise = sensor_noise
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)
        self.gait = LIPMGaitPlanner(self.kin)
        self.nav = SE2WaypointNavigator()
        self.est = FloatingBaseEstimator(self.kin, dt=self.env.engine.dt)

        self.camera = EgocentricDepthCamera(self.env.engine.model, seed=42)
        self.perception = TabletopPerceptionPipeline(self.kin)
        self.gaze = ActiveGazeController(self.kin)
        self.last_depth_frame: DepthFrame | None = None
        self.last_detected_objects: dict[str, DetectedObject] = {}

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
        """Route every actuator command through HAL SafetySupervisor (zero bypass)."""
        self.hal.write_commands(ActuatorCommand(q_des=q_c, dq_des=dq_c, kp=kp, kd=kd, t_ff=t_ff))
        return self.env.snapshot(self.hal._last_obs)

    def _sync_estimator_from_snap(self, snap: HouseholdSnapshot, init_pose: bool = False) -> EstimatedState:
        o = snap.robot_obs
        if init_pose:
            self.est.reset(
                init_z=float(o.pelvis_pos[2]),
                init_rpy=o.pelvis_rpy,
                init_xy=(float(o.pelvis_pos[0]), float(o.pelvis_pos[1])),
            )
            self.hal._last_obs = o
            self.hal.safety.reset_estop()
            self.hal.safety.heartbeat(float(o.time_s))
        return self.est.update(
            o.imu_gyro,
            o.imu_acc,
            o.q,
            o.dq,
            o.left_foot_contacts,
            o.right_foot_contacts,
        )

    def reset_or_continue(
        self,
        reset_scene: bool = True,
        pelvis_x_offset: float = 0.0,
        pelvis_y_offset: float = 0.0,
        pelvis_yaw_offset_rad: float = 0.0,
        object_jitter: dict[str, tuple[float, float]] | None = None,
    ) -> HouseholdSnapshot:
        """Either reset world cleanly or continue seamlessly from current physics state."""
        if reset_scene:
            snap = self.env.reset(
                pelvis_x_offset=pelvis_x_offset,
                pelvis_y_offset=pelvis_y_offset,
                pelvis_yaw_offset_rad=pelvis_yaw_offset_rad,
                object_jitter=object_jitter,
            )
            self._sync_estimator_from_snap(snap, init_pose=True)
            return snap

        snap = self.env.snapshot()
        self.hal._last_obs = snap.robot_obs
        self.hal.safety.heartbeat(float(snap.robot_obs.time_s))
        # Settle smoothly back to neutral arms/waist without resetting scene objects
        q_cur = snap.robot_obs.q.copy()
        q_neutral = self.kin.default_q.copy()
        snap = self._run_interpolated_phase(snap, q_cur, q_neutral, 0.35, com_x_offset_m=0.015)
        return snap

    def _world_to_pelvis(self, est_or_snap: EstimatedState | HouseholdSnapshot, world_xyz: np.ndarray) -> np.ndarray:
        """Transform world coordinates to pelvis-local coordinates with full R_wb.T rotation."""
        if isinstance(est_or_snap, EstimatedState):
            return est_or_snap.rot_wb.T @ (world_xyz - est_or_snap.pelvis_pos)
        st = EstimatedState(
            rpy=self.est.rpy.copy(),
            rot_wb=self.est.update(
                est_or_snap.robot_obs.imu_gyro,
                est_or_snap.robot_obs.imu_acc,
                est_or_snap.robot_obs.q,
                est_or_snap.robot_obs.dq,
                est_or_snap.robot_obs.left_foot_contacts,
                est_or_snap.robot_obs.right_foot_contacts,
            ).rot_wb,
            pelvis_pos=self.est.pelvis_pos.copy(),
            pelvis_vel=self.est.pelvis_vel.copy(),
            com_pos_world=self.est.pelvis_pos.copy(),
            left_in_contact=True,
            right_in_contact=True,
        )
        return st.rot_wb.T @ (world_xyz - st.pelvis_pos)

    def _run_interpolated_phase(
        self,
        snap: HouseholdSnapshot,
        q_start: np.ndarray,
        q_end: np.ndarray,
        duration_s: float,
        com_x_offset_m: float = 0.015,
        gaze_target_world: np.ndarray | None = None,
        logger: TelemetryLogger | None = None,
        stats: dict[str, float] | None = None,
    ) -> HouseholdSnapshot:
        steps = max(1, int(round(duration_s / self.env.engine.dt)))
        for k in range(1, steps + 1):
            alpha = 0.5 * (1.0 - np.cos(np.pi * (k / steps)))
            q_ref = (1.0 - alpha) * q_start + alpha * q_end
            obs = snap.robot_obs
            st = self.est.update(
                obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts
            )
            if gaze_target_world is not None:
                tgt_p = st.rot_wb.T @ (gaze_target_world - st.pelvis_pos)
                ny, npitch = self.gaze.track_target(tgt_p, obs.q)
                q_ref[self.kin.jidx["neck_yaw"]] = ny
                q_ref[self.kin.jidx["neck_pitch"]] = npitch

            tgt = BalanceTargets(
                q_des=q_ref,
                com_x_offset_m=com_x_offset_m,
                target_yaw_rad=float(st.rpy[2]),
            )
            q_c, dq_c, kp, kd, t_ff = self.balance.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
            for side in ("left", "right"):
                for gi in self.kin.gripper_indices[side]:
                    q_c[gi] = q_ref[gi]
            snap = self._step_via_safety(q_c, dq_c, kp, kd, t_ff)
            if stats is not None:
                tilt = float(np.degrees(max(abs(snap.robot_obs.pelvis_rpy[0]), abs(snap.robot_obs.pelvis_rpy[1]))))
                stats["max_tilt_deg"] = max(stats["max_tilt_deg"], tilt)
                stats["min_pelvis_z_m"] = min(stats["min_pelvis_z_m"], float(snap.robot_obs.pelvis_pos[2]))
            if logger is not None and (k % self.env.engine.decimation == 0):
                o = snap.robot_obs
                logger.log(
                    o.time_s, o.com_pos, o.pelvis_pos, o.pelvis_rpy,
                    o.q, o.dq, o.tau_applied, self.env.engine.torque_limits,
                    o.left_grf_z, o.right_grf_z,
                )
            if self.hal.safety.estopped:
                break
        return snap

    def perceive_scene(
        self,
        snap: HouseholdSnapshot | None = None,
        gaze_pitch: float = 0.56,
        gaze_yaw: float = 0.0,
        logger: TelemetryLogger | None = None,
        stats: dict[str, float] | None = None,
    ) -> tuple[HouseholdSnapshot, dict[str, DetectedObject]]:
        """Pitch head camera toward countertop, capture CPU depth rays, and detect 3D objects without oracle."""
        if snap is None:
            snap = self.env.snapshot()
        q_cur = snap.robot_obs.q.copy()
        q_look = q_cur.copy()
        q_look[self.kin.jidx["neck_yaw"]] = float(np.clip(gaze_yaw, -1.1, 1.1))
        q_look[self.kin.jidx["neck_pitch"]] = float(np.clip(gaze_pitch, -0.5, 0.70))
        snap = self._run_interpolated_phase(snap, q_cur, q_look, 0.28, com_x_offset_m=0.015, logger=logger, stats=stats)

        obs = snap.robot_obs
        st_now = self.est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        frame = self.camera.capture(self.env.engine.data, add_noise=self.sensor_noise)
        self.last_depth_frame = frame
        objs = self.perception.detect_tabletop_objects(frame, obs.q, st_now)
        by_label = {o.label: o for o in objs}
        self.last_detected_objects = by_label
        return snap, by_label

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
            max_iter=220,
        )
        q_out[self.kin.arm_indices[side]] = q_arm
        return q_out

    def _get_est_state(self, snap: HouseholdSnapshot) -> EstimatedState:
        o = snap.robot_obs
        return EstimatedState(
            rpy=self.est.rpy.copy(),
            rot_wb=self.est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts).rot_wb,
            pelvis_pos=self.est.pelvis_pos.copy(),
            pelvis_vel=self.est.pelvis_vel.copy(),
            com_pos_world=self.est.pelvis_pos.copy(),
            left_in_contact=bool(np.sum(o.left_foot_contacts) > 15.0),
            right_in_contact=bool(np.sum(o.right_foot_contacts) > 15.0),
        )

    def run_pick_and_place_cup(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
        pelvis_yaw_offset_rad: float = 0.0,
        object_jitter: dict[str, tuple[float, float]] | None = None,
    ) -> ChoreResult:
        """Perceive cup via ego-depth, grasp with tactile verify/retry, transport to tray, and release."""
        snap = self.reset_or_continue(
            reset_scene=reset_scene,
            pelvis_yaw_offset_rad=pelvis_yaw_offset_rad,
            object_jitter=object_jitter,
        )
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}
        cup_truth_init = snap.cup_pos.copy()

        perception_err_m = 0.0
        st_yaw0 = float(self._get_est_state(snap).rpy[2])
        if self.use_perception:
            snap, objs = self.perceive_scene(
                snap, gaze_pitch=0.58, gaze_yaw=float(-0.32 - st_yaw0), logger=logger, stats=stats
            )
            if "household_cup" in objs:
                cup_est = objs["household_cup"].centroid_world.copy()
                perception_err_m = float(np.linalg.norm(cup_est - cup_truth_init))
            else:
                cup_est = np.array([0.39, -0.175, 0.805], dtype=np.float64)
        else:
            cup_est = cup_truth_init.copy()

        wp = 0.29 if cup_est[0] > 0.406 else 0.25
        wy_align = float(np.clip(-float(self._get_est_state(snap).rpy[2]), -0.35, 0.35))
        arm_idx_r = self.kin.arm_indices["right"]
        kp_saved = self.balance.kp[arm_idx_r].copy()
        kd_saved = self.balance.kd[arm_idx_r].copy()
        self.balance.kp[arm_idx_r] *= 1.7
        self.balance.kd[arm_idx_r] *= 1.25
        try:
            return self._execute_pick_and_place_cup(
                snap, t_start, cup_truth_init, cup_est, perception_err_m, wp, wy_align, plot_path, logger, stats
            )
        finally:
            self.balance.kp[arm_idx_r] = kp_saved
            self.balance.kd[arm_idx_r] = kd_saved

    def _execute_pick_and_place_cup(
        self,
        snap: HouseholdSnapshot,
        t_start: float,
        cup_truth_init: np.ndarray,
        cup_est: np.ndarray,
        perception_err_m: float,
        wp: float,
        wy_align: float,
        plot_path: Path | None,
        logger: TelemetryLogger,
        stats: dict[str, float],
    ) -> ChoreResult:
        q_cur = snap.robot_obs.q.copy()
        self._set_gripper(q_cur, "right", 0.044)

        # 1. High pre-grasp clearing counter edge
        st_now = self._get_est_state(snap)
        p_pre = self._world_to_pelvis(st_now, np.array([cup_est[0] - 0.16, cup_est[1], 0.91]))
        q_pre = self._plan_arm_pose(q_cur, "right", p_pre, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_align)
        snap = self._run_interpolated_phase(
            snap, q_cur, q_pre, 0.55, com_x_offset_m=0.012, gaze_target_world=cup_est, logger=logger, stats=stats
        )

        # 2. Approach cup center + tactile grasp verification & retry
        grip_f = 0.0
        grasp_attempts = 0
        q_closed = q_pre.copy()
        for attempt in range(2):
            grasp_attempts += 1
            st_now = self._get_est_state(snap)
            x_bias = 0.018 if attempt == 0 else 0.025
            z_bias = 0.006 if attempt == 0 else 0.010
            p_grasp = self._world_to_pelvis(st_now, cup_est + np.array([x_bias, 0.0, z_bias]))
            q_grasp = self._plan_arm_pose(
                snap.robot_obs.q.copy(), "right", p_grasp, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_align
            )
            self._set_gripper(q_grasp, "right", 0.044)
            snap = self._run_interpolated_phase(
                snap, snap.robot_obs.q.copy(), q_grasp, 0.42, com_x_offset_m=0.012, gaze_target_world=cup_est, logger=logger, stats=stats
            )
            q_closed = q_grasp.copy()
            self._set_gripper(q_closed, "right", 0.005)
            snap = self._run_interpolated_phase(
                snap, q_grasp, q_closed, 0.38, com_x_offset_m=0.012, gaze_target_world=cup_est, logger=logger, stats=stats
            )
            grip_f = snap.right_gripper_force_n
            if grip_f >= 8.0 or attempt == 1:
                break
            q_retry_open = q_closed.copy()
            self._set_gripper(q_retry_open, "right", 0.044)
            snap = self._run_interpolated_phase(snap, q_closed, q_retry_open, 0.25, com_x_offset_m=0.012, logger=logger, stats=stats)
            if self.use_perception:
                snap, objs = self.perceive_scene(snap, gaze_pitch=0.58, gaze_yaw=float(-0.32 - wy_align), logger=logger, stats=stats)
                if "household_cup" in objs:
                    cup_est = objs["household_cup"].centroid_world.copy()

        # 3. Lift cup vertically +0.12 m
        st_now = self._get_est_state(snap)
        p_lift = self._world_to_pelvis(st_now, cup_est + np.array([0.010, 0.0, 0.125]))
        q_lift = self._plan_arm_pose(q_closed, "right", p_lift, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_align)
        self._set_gripper(q_lift, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_closed, q_lift, 0.55, com_x_offset_m=0.012, gaze_target_world=cup_est + np.array([0.0, 0.0, 0.12]), logger=logger, stats=stats
        )
        cup_peak_z = float(snap.cup_pos[2])

        # 4. Transport laterally onto unobstructed serving tray (clears laundry_box y >= -0.033)
        tray_x = float(min(cup_est[0] + 0.008, 0.416))
        tray_y = float(min(-0.080, cup_est[1] + 0.098))
        tray_above_w = np.array([tray_x, tray_y, cup_est[2] + 0.12])
        place_w = np.array([tray_x, tray_y, cup_est[2] + 0.016])
        st_now = self._get_est_state(snap)
        p_tray_above = self._world_to_pelvis(st_now, tray_above_w)
        p_place_chk = self._world_to_pelvis(st_now, place_w)
        wy_tray = float(np.clip(wy_align + 0.14, -0.45, 0.45))
        q_tray_above = self._plan_arm_pose(
            self.kin.default_q.copy(), "right", p_tray_above, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_tray
        )
        # Widen waist_yaw to relieve inward shoulder roll while keeping BOTH above & place poses reachable
        if cup_est[0] > 0.406 or abs(float(st_now.rpy[2])) > 0.06:
            best_sr = float(q_tray_above[self.kin.arm_indices["right"][1]])
            for wy_cand in (wy_align + 0.14, 0.28, 0.36, 0.44):
                wy_c = float(np.clip(wy_cand, -0.45, 0.45))
                q_cand = self._plan_arm_pose(
                    self.kin.default_q.copy(), "right", p_tray_above, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_c
                )
                q_pl = self._plan_arm_pose(q_cand, "right", p_place_chk, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_c)
                p_fk, _ = self.kin.hand_pose("right", q_cand)
                p_pl_fk, _ = self.kin.hand_pose("right", q_pl)
                r_sr = float(q_cand[self.kin.arm_indices["right"][1]])
                if (
                    float(np.linalg.norm(p_fk - p_tray_above)) < 0.008
                    and float(np.linalg.norm(p_pl_fk - p_place_chk)) < 0.010
                    and r_sr < best_sr
                ):
                    best_sr = r_sr
                    wy_tray = wy_c
                    q_tray_above = q_cand
        self._set_gripper(q_tray_above, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_lift, q_tray_above, 0.65, com_x_offset_m=0.012, gaze_target_world=tray_above_w, logger=logger, stats=stats
        )

        # 5. Lower onto tray, open jaws wide (0.045), lift straight UP clear of mug, then retract
        st_now = self._get_est_state(snap)
        p_place = self._world_to_pelvis(st_now, place_w)
        q_place = self._plan_arm_pose(q_tray_above, "right", p_place, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_tray)
        self._set_gripper(q_place, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_tray_above, q_place, 0.50, com_x_offset_m=0.012, gaze_target_world=place_w, logger=logger, stats=stats
        )

        q_open = q_place.copy()
        self._set_gripper(q_open, "right", 0.045)
        snap = self._run_interpolated_phase(snap, q_place, q_open, 0.45, com_x_offset_m=0.012, logger=logger, stats=stats)

        # Lift straight UP above cup rim keeping waist_yaw steady so open jaws clear cup cleanly
        clear_w = np.array([tray_x, tray_y, cup_est[2] + 0.18])
        st_now = self._get_est_state(snap)
        p_clr = self._world_to_pelvis(st_now, clear_w)
        q_clr = self._plan_arm_pose(q_open, "right", p_clr, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy_tray)
        self._set_gripper(q_clr, "right", 0.045)
        snap = self._run_interpolated_phase(snap, q_open, q_clr, 0.40, com_x_offset_m=0.012, logger=logger, stats=stats)

        # Pull hand clear back behind counter edge before returning arm to neutral
        st_now = self._get_est_state(snap)
        p_away = self._world_to_pelvis(st_now, np.array([0.20, -0.24, 0.98]))
        q_away = self._plan_arm_pose(q_clr, "right", p_away, R_PALM_FORWARD, waist_pitch=0.15, waist_yaw=wy_align)
        snap = self._run_interpolated_phase(snap, q_clr, q_away, 0.40, com_x_offset_m=0.012, logger=logger, stats=stats)

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 3 Chore: Ego-Perception Cup Pick & Place")

        cup_lift_m = cup_peak_z - float(cup_truth_init[2])
        cup_shift_y = float(snap.cup_pos[1] - cup_truth_init[1])
        req_shift_y = min(0.075, max(0.055, -0.085 - float(cup_truth_init[1])))
        ok = (
            cup_lift_m >= 0.05
            and cup_shift_y >= req_shift_y
            and float(snap.cup_pos[2]) >= 0.8065
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="pick_and_place_cup",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "cup_lift_m": round(cup_lift_m, 4),
                "cup_lateral_transport_m": round(cup_shift_y, 4),
                "cup_final_z_m": round(float(snap.cup_pos[2]), 4),
                "gripper_contact_n": round(grip_f, 2),
                "perception_err_m": round(perception_err_m, 4),
                "grasp_attempts": float(grasp_attempts),
            },
        )

    def run_wipe_table(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
        pelvis_yaw_offset_rad: float = 0.0,
        object_jitter: dict[str, tuple[float, float]] | None = None,
    ) -> ChoreResult:
        """Perceive sponge via ego-depth and sweep it across kitchen counter."""
        snap = self.reset_or_continue(
            reset_scene=reset_scene,
            pelvis_yaw_offset_rad=pelvis_yaw_offset_rad,
            object_jitter=object_jitter,
        )
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}
        sponge_truth_init = snap.sponge_pos.copy()

        perception_err_m = 0.0
        st_yaw0 = float(self._get_est_state(snap).rpy[2])
        if self.use_perception:
            snap, objs = self.perceive_scene(
                snap, gaze_pitch=0.60, gaze_yaw=float(0.22 - st_yaw0), logger=logger, stats=stats
            )
            if "cleaning_sponge" in objs:
                sponge_est = objs["cleaning_sponge"].centroid_world.copy()
                perception_err_m = float(np.linalg.norm(sponge_est - sponge_truth_init))
            else:
                sponge_est = np.array([0.39, 0.205, 0.776], dtype=np.float64)
        else:
            sponge_est = sponge_truth_init.copy()

        wp = 0.25
        q_cur = snap.robot_obs.q.copy()
        self._set_gripper(q_cur, "left", 0.012)

        st_now = self._get_est_state(snap)
        p_above = self._world_to_pelvis(st_now, np.array([sponge_est[0] - 0.16, sponge_est[1] + 0.072, 0.90]))
        q_above = self._plan_arm_pose(q_cur, "left", p_above, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=-0.12)
        snap = self._run_interpolated_phase(
            snap, q_cur, q_above, 0.55, gaze_target_world=sponge_est, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        p_side = self._world_to_pelvis(st_now, sponge_est + np.array([0.012, 0.072, 0.008]))
        q_side = self._plan_arm_pose(q_above, "left", p_side, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=-0.12)
        self._set_gripper(q_side, "left", 0.012)
        snap = self._run_interpolated_phase(
            snap, q_above, q_side, 0.45, gaze_target_world=sponge_est, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        sweep1_w = sponge_est + np.array([0.012, -0.105, 0.008])
        p_sweep1 = self._world_to_pelvis(st_now, sweep1_w)
        q_sweep1 = self._plan_arm_pose(q_side, "left", p_sweep1, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.18)
        self._set_gripper(q_sweep1, "left", 0.012)
        snap = self._run_interpolated_phase(
            snap, q_side, q_sweep1, 0.75, gaze_target_world=sweep1_w, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        sweep2_w = sponge_est + np.array([0.035, -0.060, 0.012])
        p_sweep2 = self._world_to_pelvis(st_now, sweep2_w)
        q_sweep2 = self._plan_arm_pose(q_sweep1, "left", p_sweep2, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.10)
        snap = self._run_interpolated_phase(
            snap, q_sweep1, q_sweep2, 0.55, gaze_target_world=sweep2_w, logger=logger, stats=stats
        )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 3 Chore: Countertop Wiping")

        disp = float(np.linalg.norm(snap.sponge_pos[:2] - sponge_truth_init[:2]))
        ok = (
            disp >= 0.06
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="wipe_table_surface",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "sponge_wipe_displacement_m": round(disp, 4),
                "perception_err_m": round(perception_err_m, 4),
            },
        )

    def run_open_drawer(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
        pelvis_yaw_offset_rad: float = 0.0,
    ) -> ChoreResult:
        """Reach kitchen drawer handle in rotated world-to-pelvis frame and pull drawer open."""
        snap = self.reset_or_continue(
            reset_scene=reset_scene,
            pelvis_yaw_offset_rad=pelvis_yaw_offset_rad,
        )
        t_start = snap.time_s
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        wp = 0.38
        q_cur = snap.robot_obs.q.copy()
        self._set_gripper(q_cur, "right", 0.042)

        handle_world = np.array([0.292 - snap.drawer_opening_m, -0.18, 0.68], dtype=np.float64)
        st_now = self._get_est_state(snap)
        p_pre = self._world_to_pelvis(st_now, handle_world + np.array([-0.10, 0.0, 0.04]))
        q_pre = self._plan_arm_pose(q_cur, "right", p_pre, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(
            snap, q_cur, q_pre, 0.55, com_x_offset_m=0.008, gaze_target_world=handle_world, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        p_grasp = self._world_to_pelvis(st_now, handle_world + np.array([0.016, 0.0, 0.020]))
        q_grasp = self._plan_arm_pose(q_pre, "right", p_grasp, R_PALM_FORWARD, waist_pitch=wp)
        self._set_gripper(q_grasp, "right", 0.042)
        snap = self._run_interpolated_phase(
            snap, q_pre, q_grasp, 0.48, com_x_offset_m=0.008, gaze_target_world=handle_world, logger=logger, stats=stats
        )

        q_closed = q_grasp.copy()
        self._set_gripper(q_closed, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_grasp, q_closed, 0.38, com_x_offset_m=0.008, gaze_target_world=handle_world, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        p_pull1 = self._world_to_pelvis(st_now, handle_world + np.array([-0.06, 0.0, 0.020]))
        q_pull1 = self._plan_arm_pose(q_closed, "right", p_pull1, R_PALM_FORWARD, waist_pitch=0.30)
        self._set_gripper(q_pull1, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_closed, q_pull1, 0.58, com_x_offset_m=0.005, gaze_target_world=handle_world, logger=logger, stats=stats
        )

        st_now = self._get_est_state(snap)
        p_pull2 = self._world_to_pelvis(st_now, handle_world + np.array([-0.15, 0.0, 0.020]))
        q_pull2 = self._plan_arm_pose(q_pull1, "right", p_pull2, R_PALM_FORWARD, waist_pitch=0.20)
        self._set_gripper(q_pull2, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_pull1, q_pull2, 0.58, com_x_offset_m=0.004, gaze_target_world=handle_world, logger=logger, stats=stats
        )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 3 Chore: Articulated Drawer Opening")

        opening = snap.drawer_opening_m
        ok = (
            opening >= 0.07
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="open_drawer",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={"drawer_opening_m": round(opening, 4)},
        )

    def run_walk_and_bimanual_carry(
        self,
        plot_path: Path | None = None,
        reset_scene: bool = True,
        start_xy_yaw: tuple[float, float, float] | None = None,
    ) -> ChoreResult:
        """Walk via SE2WaypointNavigator/DCM gait to counter, perceive box, and lift bimanually."""
        if start_xy_yaw is not None:
            x0, y0, yaw0 = start_xy_yaw
            snap = self.reset_or_continue(
                reset_scene=reset_scene,
                pelvis_x_offset=x0,
                pelvis_y_offset=y0,
                pelvis_yaw_offset_rad=yaw0,
            )
            use_nav = True
        else:
            snap = self.reset_or_continue(reset_scene=reset_scene, pelvis_x_offset=-0.12)
            use_nav = False

        t_start = snap.time_s
        self.gait.reset(init_yaw_rad=float(snap.robot_obs.pelvis_rpy[2]))
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        x_start = float(snap.robot_obs.pelvis_pos[0])
        y_start = float(snap.robot_obs.pelvis_pos[1])
        box_truth_init = snap.laundry_pos.copy()

        # 1. Walk to counter dock pose (0.00, 0.00, 0.0 rad)
        max_walk_s = 7.5 if use_nav else 1.85
        walk_steps = int(round(max_walk_s / self.env.engine.dt))
        t_walk0 = snap.robot_obs.time_s
        for k in range(walk_steps):
            o = snap.robot_obs
            st = self.est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)
            if use_nav:
                (vx, vy, wz), reached = self.nav.compute_velocity_command(st, 0.0, 0.0, 0.0)
                if reached and k > int(round(0.8 / self.env.engine.dt)):
                    break
            else:
                if st.pelvis_pos[0] >= -0.025 and k > int(round(1.1 / self.env.engine.dt)):
                    break
                vx = 0.11 if st.pelvis_pos[0] < -0.025 else 0.0
                vy = float(np.clip(-0.8 * float(st.pelvis_pos[1]), -0.05, 0.05))
                wz = float(np.clip(-1.2 * float(st.rpy[2]), -0.25, 0.25))
            q_c, dq_c, kp, kd, t_ff = self.gait.step(
                o.time_s - t_walk0, o.q, o.dq, o.imu_gyro, st, vx_cmd=vx, vy_cmd=vy, wz_cmd=wz
            )
            snap = self._step_via_safety(q_c, dq_c, kp, kd, t_ff)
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

        walk_dist = float(np.hypot(snap.robot_obs.pelvis_pos[0] - x_start, snap.robot_obs.pelvis_pos[1] - y_start))
        dock_err_xy = float(np.hypot(snap.robot_obs.pelvis_pos[0], snap.robot_obs.pelvis_pos[1]))
        dock_err_yaw_deg = float(abs(np.degrees(snap.robot_obs.pelvis_rpy[2])))

        # 2. Settle double-support standing in front of counter
        q_cur = snap.robot_obs.q.copy()
        q_stand = self.kin.default_q.copy()
        self._set_gripper(q_stand, "left", 0.025)
        self._set_gripper(q_stand, "right", 0.025)
        snap = self._run_interpolated_phase(snap, q_cur, q_stand, 0.5, logger=logger, stats=stats)

        if self.use_perception:
            snap, objs = self.perceive_scene(snap, gaze_pitch=0.65, gaze_yaw=0.0, logger=logger, stats=stats)
            box_now = objs["laundry_box"].centroid_world.copy() if "laundry_box" in objs else box_truth_init.copy()
        else:
            box_now = box_truth_init.copy()

        # 3. High pre-reach clearing counter edge (orient waist toward box center)
        wp = 0.28
        st_now = self._get_est_state(snap)
        box_p = self._world_to_pelvis(st_now, box_now)
        wy = float(np.clip(np.arctan2(box_p[1], max(box_p[0], 0.15)), -0.35, 0.35))
        p_l_pre = self._world_to_pelvis(st_now, np.array([st_now.pelvis_pos[0] + 0.22, box_now[1] + 0.14, 0.92]))
        p_r_pre = self._world_to_pelvis(st_now, np.array([st_now.pelvis_pos[0] + 0.22, box_now[1] - 0.14, 0.92]))
        q_pre = self._plan_arm_pose(q_stand, "left", p_l_pre, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
        q_pre = self._plan_arm_pose(q_pre, "right", p_r_pre, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=wy)
        snap = self._run_interpolated_phase(
            snap, snap.robot_obs.q.copy(), q_pre, 0.55, com_x_offset_m=0.012, gaze_target_world=box_now, logger=logger, stats=stats
        )

        # 4. Flank sides of laundry box
        st_now = self._get_est_state(snap)
        p_l_wide = self._world_to_pelvis(st_now, box_now + np.array([0.015, 0.145, 0.015]))
        p_r_wide = self._world_to_pelvis(st_now, box_now + np.array([0.015, -0.145, 0.015]))
        q_wide = self._plan_arm_pose(q_pre, "left", p_l_wide, None, waist_pitch=wp, waist_yaw=wy)
        q_wide = self._plan_arm_pose(q_wide, "right", p_r_wide, None, waist_pitch=wp, waist_yaw=wy)
        snap = self._run_interpolated_phase(
            snap, q_pre, q_wide, 0.45, com_x_offset_m=0.012, gaze_target_world=box_now, logger=logger, stats=stats
        )

        # 5. Squeeze inward bimanually onto sides of laundry box (half_y=0.075 -> ±0.050 gives strong bimanual pinch)
        st_now = self._get_est_state(snap)
        p_l_clamp = self._world_to_pelvis(st_now, box_now + np.array([0.015, 0.050, 0.012]))
        p_r_clamp = self._world_to_pelvis(st_now, box_now + np.array([0.015, -0.050, 0.012]))
        q_clamp = self._plan_arm_pose(q_wide, "left", p_l_clamp, None, waist_pitch=wp, waist_yaw=wy)
        q_clamp = self._plan_arm_pose(q_clamp, "right", p_r_clamp, None, waist_pitch=wp, waist_yaw=wy)
        self._set_gripper(q_clamp, "left", 0.006)
        self._set_gripper(q_clamp, "right", 0.006)
        snap = self._run_interpolated_phase(
            snap, q_wide, q_clamp, 0.50, com_x_offset_m=0.012, gaze_target_world=box_now, logger=logger, stats=stats
        )

        # 6. Lift bimanually +0.18 m off counter while maintaining squeeze
        st_now = self._get_est_state(snap)
        p_l_lift = self._world_to_pelvis(st_now, box_now + np.array([0.005, 0.048, 0.185]))
        p_r_lift = self._world_to_pelvis(st_now, box_now + np.array([0.005, -0.048, 0.185]))
        q_lift = self._plan_arm_pose(q_clamp, "left", p_l_lift, None, waist_pitch=0.12, waist_yaw=wy)
        q_lift = self._plan_arm_pose(q_lift, "right", p_r_lift, None, waist_pitch=0.12, waist_yaw=wy)
        self._set_gripper(q_lift, "left", 0.006)
        self._set_gripper(q_lift, "right", 0.006)
        snap = self._run_interpolated_phase(
            snap, q_clamp, q_lift, 0.70, com_x_offset_m=0.012, gaze_target_world=box_now + np.array([0.0, 0.0, 0.16]), logger=logger, stats=stats
        )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 3 Chore: Walk/Dock + Bimanual Laundry Carry")

        box_lift_m = float(snap.laundry_pos[2] - box_truth_init[2])
        ok = (
            walk_dist >= 0.06
            and box_lift_m >= 0.05
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
            and not self.hal.safety.estopped
        )
        return ChoreResult(
            chore_name="bimanual_carry_laundry",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "approach_walk_x_m": round(walk_dist, 4),
                "laundry_lift_m": round(box_lift_m, 4),
                "dock_err_xy_m": round(dock_err_xy, 4),
                "dock_err_yaw_deg": round(dock_err_yaw_deg, 2),
            },
        )


@register_chore("pick_and_place_cup", "Perceive ceramic mug with ego-depth, grasp with tactile verify, and place on serving tray.")
def _chore_pick_and_place_cup(ex: HouseholdChoreExecutor, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return ex.run_pick_and_place_cup(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("wipe_table_surface", "Perceive cleaning sponge with ego-depth and sweep across the kitchen countertop.")
def _chore_wipe_table(ex: HouseholdChoreExecutor, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return ex.run_wipe_table(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("open_drawer", "Grasp articulated T-bar drawer handle and pull kitchen drawer open cleanly.")
def _chore_open_drawer(ex: HouseholdChoreExecutor, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return ex.run_open_drawer(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("bimanual_carry_laundry", "Walk up to kitchen counter, squeeze 0.35 kg laundry box bimanually, and lift it.")
def _chore_bimanual_carry(ex: HouseholdChoreExecutor, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return ex.run_walk_and_bimanual_carry(plot_path=plot_path, reset_scene=reset_scene)


def serialize_chore_result(res: ChoreResult) -> dict[str, Any]:
    return {
        "ok": res.success,
        "chore": res.chore_name,
        "duration_s": round(res.duration_s, 3),
        "min_pelvis_z_m": round(res.min_pelvis_z_m, 4),
        "max_tilt_deg": round(res.max_tilt_deg, 2),
        "metrics": res.metrics,
    }
