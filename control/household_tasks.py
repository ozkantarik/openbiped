"""Closed-loop whole-body household chore controllers for OpenBiped Series 2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.kinematics import HumanoidKinematics, _roty
from control.state_estimator import FloatingBaseEstimator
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


# Registry of named household chores, populated via @register_chore.
CHORE_REGISTRY: dict[str, Callable[..., ChoreResult]] = {}

_F = TypeVar("_F", bound=Callable[..., ChoreResult])


def register_chore(name: str) -> Callable[[_F], _F]:
    """Decorator registering a HouseholdChoreExecutor method under ``name``."""

    def decorator(func: _F) -> _F:
        CHORE_REGISTRY[name] = func
        return func

    return decorator


def get_registered_chore(name: str) -> Callable[..., ChoreResult] | None:
    """Return the executor method registered as ``name``, if any."""
    return CHORE_REGISTRY.get(name)


class HouseholdChoreExecutor:
    """Executes closed-loop loco-manipulation household chores in MuJoCo."""

    def __init__(self, env: HouseholdSimEnv | None = None) -> None:
        self.env = env or HouseholdSimEnv()
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)
        self.gait = LIPMGaitPlanner(self.kin)
        self.est = FloatingBaseEstimator(self.kin, dt=self.env.engine.dt)
        self._robot_body_ids = getattr(self.env, "robot_body_ids", frozenset())

    def _set_gripper(self, q_des: np.ndarray, side: str, opening_m: float) -> None:
        for idx in self.kin.gripper_indices[side]:
            q_des[idx] = opening_m

    def _run_interpolated_phase(
        self,
        snap: HouseholdSnapshot,
        q_start: np.ndarray,
        q_end: np.ndarray,
        duration_s: float,
        com_x_offset_m: float = 0.015,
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
            tgt = BalanceTargets(q_des=q_ref, com_x_offset_m=com_x_offset_m)
            q_c, dq_c, kp, kd, t_ff = self.balance.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
            for side in ("left", "right"):
                for gi in self.kin.gripper_indices[side]:
                    q_c[gi] = q_ref[gi]
            snap = self.env.step_pd(q_c, dq_c, kp, kd, t_ff)
            if stats is not None:
                tilt = float(np.degrees(max(abs(snap.robot_obs.pelvis_rpy[0]), abs(snap.robot_obs.pelvis_rpy[1]))))
                stats["max_tilt_deg"] = max(stats["max_tilt_deg"], tilt)
                stats["min_pelvis_z_m"] = min(stats["min_pelvis_z_m"], float(snap.robot_obs.pelvis_pos[2]))
                stats["self_collision_steps"] = stats.get("self_collision_steps", 0.0) + (
                    1.0 if self._has_self_collision() else 0.0
                )
            if logger is not None and (k % self.env.engine.decimation == 0):
                o = snap.robot_obs
                logger.log(
                    o.time_s, o.com_pos, o.pelvis_pos, o.pelvis_rpy,
                    o.q, o.dq, o.tau_applied, self.env.engine.torque_limits,
                    o.left_grf_z, o.right_grf_z,
                )
        return snap

    def _has_self_collision(self) -> bool:
        """True when any contact joins two geoms belonging to the robot itself."""
        if not self._robot_body_ids:
            return False
        model = self.env.engine.model
        data = self.env.engine.data
        for i in range(data.ncon):
            con = data.contact[i]
            if (
                int(model.geom_bodyid[int(con.geom1)]) in self._robot_body_ids
                and int(model.geom_bodyid[int(con.geom2)]) in self._robot_body_ids
            ):
                return True
        return False

    def _world_to_pelvis(self, snap: HouseholdSnapshot, world_xyz: np.ndarray) -> np.ndarray:
        return world_xyz - snap.robot_obs.pelvis_pos

    def _plan_arm_pose(
        self,
        q_base: np.ndarray,
        side: str,
        pelvis_target: np.ndarray,
        target_rot: np.ndarray,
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
            max_iter=160,
        )
        q_out[self.kin.arm_indices[side]] = q_arm
        return q_out

    def run_pick_and_place_cup(self, plot_path: Path | None = None) -> ChoreResult:
        """Grasp cup on kitchen counter, lift it in mid-air, transport to serving tray, and release."""
        snap = self.env.reset()
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        cup_init = snap.cup_pos.copy()
        wp = 0.25
        q_cur = self.kin.default_q.copy()
        self._set_gripper(q_cur, "right", 0.042)

        # 1. High pre-grasp clearing counter edge
        p_pre = self._world_to_pelvis(snap, np.array([0.23, cup_init[1], 0.91]))
        q_pre = self._plan_arm_pose(q_cur, "right", p_pre, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_cur, q_pre, 0.6, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 2. Approach cup center (compensating ~1.5 cm static arm PD sag)
        p_grasp = self._world_to_pelvis(snap, snap.cup_pos + np.array([0.015, 0.0, 0.015]))
        q_grasp = self._plan_arm_pose(q_pre, "right", p_grasp, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_pre, q_grasp, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 3. Close parallel gripper jaws firmly
        q_closed = q_grasp.copy()
        self._set_gripper(q_closed, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_grasp, q_closed, 0.4, com_x_offset_m=0.012, logger=logger, stats=stats)
        grip_f = snap.right_gripper_force_n

        # 4. Lift cup vertically +0.11 m
        p_lift = self._world_to_pelvis(snap, cup_init + np.array([0.015, 0.0, 0.13]))
        q_lift = self._plan_arm_pose(q_closed, "right", p_lift, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_closed, q_lift, 0.6, com_x_offset_m=0.012, logger=logger, stats=stats)
        cup_peak_z = float(snap.cup_pos[2])

        # 5. Transport laterally to serving tray
        p_tray_above = self._world_to_pelvis(snap, np.array([cup_init[0] + 0.015, -0.025, cup_init[2] + 0.12]))
        q_tray_above = self._plan_arm_pose(self.kin.default_q.copy(), "right", p_tray_above, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.28)
        self._set_gripper(q_tray_above, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_lift, q_tray_above, 0.7, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 6. Lower onto tray and release
        p_place = self._world_to_pelvis(snap, np.array([cup_init[0] + 0.015, -0.025, cup_init[2] + 0.015]))
        q_place = self._plan_arm_pose(q_tray_above, "right", p_place, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.28)
        self._set_gripper(q_place, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_tray_above, q_place, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats)

        q_open = q_place.copy()
        self._set_gripper(q_open, "right", 0.042)
        snap = self._run_interpolated_phase(snap, q_place, q_open, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats)

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 2 Chore: Kitchen Cup Pick & Place")

        cup_lift_m = cup_peak_z - float(cup_init[2])
        cup_shift_y = float(snap.cup_pos[1] - cup_init[1])
        ok = (
            cup_lift_m >= 0.05
            and cup_shift_y >= 0.075
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
        )
        return ChoreResult(
            chore_name="pick_and_place_cup",
            success=ok,
            duration_s=snap.time_s,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "cup_lift_m": round(cup_lift_m, 4),
                "cup_lateral_transport_m": round(cup_shift_y, 4),
                "cup_final_z_m": round(float(snap.cup_pos[2]), 4),
                "gripper_contact_n": round(grip_f, 2),
            },
        )

    def run_wipe_table(self, plot_path: Path | None = None) -> ChoreResult:
        """Use left hand forward-angled to sweep cleaning sponge across counter surface."""
        snap = self.env.reset()
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        sponge_init = snap.sponge_pos.copy()
        wp = 0.25
        q_cur = self.kin.default_q.copy()
        self._set_gripper(q_cur, "left", 0.012)

        # 1. Clear counter edge high on left
        p_above = self._world_to_pelvis(snap, np.array([0.23, sponge_init[1] + 0.07, 0.90]))
        q_above = self._plan_arm_pose(q_cur, "left", p_above, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=-0.12)
        snap = self._run_interpolated_phase(snap, q_cur, q_above, 0.6, logger=logger, stats=stats)

        # 2. Move beside sponge (+y side) at sponge height
        p_side = self._world_to_pelvis(snap, sponge_init + np.array([0.02, 0.070, 0.014]))
        q_side = self._plan_arm_pose(q_above, "left", p_side, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=-0.12)
        snap = self._run_interpolated_phase(snap, q_above, q_side, 0.5, logger=logger, stats=stats)

        # 3. Sweep sponge inward across counter (-y) and slightly forward/back
        p_sweep1 = self._world_to_pelvis(snap, sponge_init + np.array([0.02, -0.11, 0.014]))
        q_sweep1 = self._plan_arm_pose(q_side, "left", p_sweep1, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.20)
        snap = self._run_interpolated_phase(snap, q_side, q_sweep1, 0.8, logger=logger, stats=stats)

        p_sweep2 = self._world_to_pelvis(snap, sponge_init + np.array([0.04, -0.05, 0.014]))
        q_sweep2 = self._plan_arm_pose(q_sweep1, "left", p_sweep2, R_PALM_FORWARD, waist_pitch=wp, waist_yaw=0.10)
        snap = self._run_interpolated_phase(snap, q_sweep1, q_sweep2, 0.6, logger=logger, stats=stats)

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 2 Chore: Countertop Wiping")

        disp = float(np.linalg.norm(snap.sponge_pos[:2] - sponge_init[:2]))
        ok = disp >= 0.06 and stats["max_tilt_deg"] < 15.0 and stats["min_pelvis_z_m"] > 0.65
        return ChoreResult(
            chore_name="wipe_table_surface",
            success=ok,
            duration_s=snap.time_s,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={"sponge_wipe_displacement_m": round(disp, 4)},
        )

    def run_open_drawer(self, plot_path: Path | None = None) -> ChoreResult:
        """Reach kitchen drawer handle, grasp it, and pull drawer open while bracing stance."""
        snap = self.env.reset()
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        wp = 0.38
        q_cur = self.kin.default_q.copy()
        self._set_gripper(q_cur, "right", 0.042)

        # T-bar stem sits behind crossbar at world (0.292, -0.18, 0.68), crossbar at x=0.266
        handle_world = np.array([0.292, -0.18, 0.68], dtype=np.float64)
        p_pre = self._world_to_pelvis(snap, handle_world + np.array([-0.10, 0.0, 0.04]))
        q_pre = self._plan_arm_pose(q_cur, "right", p_pre, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_cur, q_pre, 0.6, com_x_offset_m=0.008, logger=logger, stats=stats)

        # Approach with wide jaws over stem (between counter and crossbar)
        p_grasp = self._world_to_pelvis(snap, handle_world + np.array([0.015, 0.0, 0.020]))
        q_grasp = self._plan_arm_pose(q_cur, "right", p_grasp, R_PALM_FORWARD, waist_pitch=wp)
        self._set_gripper(q_grasp, "right", 0.042)
        snap = self._run_interpolated_phase(snap, q_pre, q_grasp, 0.5, com_x_offset_m=0.008, logger=logger, stats=stats)

        q_closed = q_grasp.copy()
        self._set_gripper(q_closed, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_grasp, q_closed, 0.4, com_x_offset_m=0.008, logger=logger, stats=stats)

        # Pull backward smoothly along -X in two waypoints
        p_pull1 = self._world_to_pelvis(snap, handle_world + np.array([-0.06, 0.0, 0.020]))
        q_pull1 = self._plan_arm_pose(q_closed, "right", p_pull1, R_PALM_FORWARD, waist_pitch=0.30)
        self._set_gripper(q_pull1, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_closed, q_pull1, 0.6, com_x_offset_m=0.005, logger=logger, stats=stats)

        p_pull2 = self._world_to_pelvis(snap, handle_world + np.array([-0.14, 0.0, 0.020]))
        q_pull2 = self._plan_arm_pose(q_pull1, "right", p_pull2, R_PALM_FORWARD, waist_pitch=0.20)
        self._set_gripper(q_pull2, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_pull1, q_pull2, 0.6, com_x_offset_m=0.004, logger=logger, stats=stats)

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 2 Chore: Articulated Drawer Opening")

        opening = snap.drawer_opening_m
        ok = opening >= 0.07 and stats["max_tilt_deg"] < 15.0 and stats["min_pelvis_z_m"] > 0.65
        return ChoreResult(
            chore_name="open_drawer",
            success=ok,
            duration_s=snap.time_s,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={"drawer_opening_m": round(opening, 4)},
        )

    @register_chore("close_drawer")
    def run_close_drawer(
        self,
        plot_path: Path | None = None,
        drawer_opening_m: float = 0.17,
        friction_scale: float | None = None,
        pelvis_x_offset: float = -0.10,
    ) -> ChoreResult:
        """Push an open kitchen drawer shut with a closed right palm.

        Starts from ``drawer_opening_m`` (default 0.17 m, i.e. ``drawer_slide``
        well past the 0.14 m opened threshold) with the robot stepped back so
        the open drawer front clears the legs.  The right hand approaches the
        drawer flange, a hand-mounted egocentric depth camera refines the
        flange alignment from depth hits, and the closed gripper then pushes
        the flange straight back along +X in graded steps until the slide is
        shut (``drawer_opening_m <= 0.02``), before retracting clear.
        """
        snap = self.env.reset(pelvis_x_offset=pelvis_x_offset, drawer_opening_m=drawer_opening_m)
        if friction_scale is not None:
            # env.reset() re-applies domain randomization; scaling afterwards
            # pins every geom's sliding friction for this episode.
            self.env.set_friction_scale(friction_scale)
            snap = self.env.snapshot()
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        opening_initial = float(snap.drawer_opening_m)
        # Drawer handle flange: center x when shut, and its front face x.
        handle_closed_x = float(snap.drawer_handle_pos[0] + snap.drawer_opening_m)
        handle_half_x = 0.008  # drawer_handle geom half-size along X in the MJCF
        front_closed_x = handle_closed_x - handle_half_x
        front_x = front_closed_x - opening_initial
        # Closed fingers form the pushing block; fingertip sits ~4 mm ahead
        # of the hand site, and targets lead the flange by 10 mm to absorb
        # static arm PD sag without slamming the slide stop.
        tip_lead_m = 0.004
        push_lead_m = 0.010

        def site_x_for_opening(opening: float, ref_front_closed_x: float) -> float:
            return ref_front_closed_x - opening - tip_lead_m + push_lead_m

        wp = 0.30
        q_cur = self.kin.default_q.copy()
        self._set_gripper(q_cur, "right", 0.005)

        # 1. High pre-push pose in front of (and above) the open flange.
        p_pre = self._world_to_pelvis(snap, np.array([front_x - 0.10, -0.18, 0.74]))
        q_pre = self._plan_arm_pose(q_cur, "right", p_pre, R_PALM_FORWARD, waist_pitch=wp)
        self._set_gripper(q_pre, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_cur, q_pre, 0.6, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 2. Descend to just in front of the flange at flange height.
        p_align = self._world_to_pelvis(snap, np.array([front_x - 0.035, -0.18, 0.68]))
        q_align = self._plan_arm_pose(q_pre, "right", p_align, R_PALM_FORWARD, waist_pitch=wp)
        self._set_gripper(q_align, "right", 0.005)
        snap = self._run_interpolated_phase(snap, q_pre, q_align, 0.5, com_x_offset_m=0.015, logger=logger, stats=stats)

        # 3. Egocentric depth alignment: refine flange y/z/front-x from the
        #    hand-mounted camera; fall back to the snapshot pose if the
        #    flange is out of view.
        align_y, align_z = -0.18, 0.68
        ref_front_closed_x = front_closed_x
        cam_estimate = self.env.make_depth_camera(site_name="right_hand_site").locate_drawer_handle()
        if cam_estimate is not None:
            align_y = float(cam_estimate[1])
            align_z = float(cam_estimate[2])
            ref_front_closed_x = float(cam_estimate[0] + handle_half_x + snap.drawer_opening_m)
            p_cam = self._world_to_pelvis(
                snap, np.array([float(cam_estimate[0]) - 0.035, align_y, align_z])
            )
            q_cam = self._plan_arm_pose(q_align, "right", p_cam, R_PALM_FORWARD, waist_pitch=wp)
            self._set_gripper(q_cam, "right", 0.005)
            snap = self._run_interpolated_phase(
                snap, q_align, q_cam, 0.4, com_x_offset_m=0.015, logger=logger, stats=stats
            )
            q_align = q_cam

        # 4. Palm push: graded steps along +X to shut, leaning the CoM
        #    forward (com_x_offset) to brace the drawer reaction.  Waist
        #    pitch eases off as the arm extends, keeping the torso braced.
        q_prev = q_align
        for desired_opening, waist_pitch in ((0.10, 0.30), (0.05, 0.26), (0.0, 0.22)):
            p_push = self._world_to_pelvis(
                snap,
                np.array([site_x_for_opening(desired_opening, ref_front_closed_x), align_y, align_z]),
            )
            q_push = self._plan_arm_pose(q_prev, "right", p_push, R_PALM_FORWARD, waist_pitch=waist_pitch)
            self._set_gripper(q_push, "right", 0.005)
            snap = self._run_interpolated_phase(
                snap, q_prev, q_push, 0.7, com_x_offset_m=0.020, logger=logger, stats=stats
            )
            q_prev = q_push

        # 5. Retract straight back clear of the shut flange (no drag-open).
        p_retract = self._world_to_pelvis(
            snap, np.array([ref_front_closed_x - 0.09, align_y, align_z])
        )
        q_retract = self._plan_arm_pose(q_prev, "right", p_retract, R_PALM_FORWARD, waist_pitch=0.22)
        self._set_gripper(q_retract, "right", 0.005)
        snap = self._run_interpolated_phase(
            snap, q_prev, q_retract, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats
        )

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 2 Chore: Articulated Drawer Closing")

        opening_final = float(snap.drawer_opening_m)
        ok = (
            opening_final <= 0.02
            and stats["max_tilt_deg"] < 10.0
            and stats["min_pelvis_z_m"] > 0.65
            and stats.get("self_collision_steps", 0.0) == 0.0
        )
        metrics = {
            "drawer_opening_m": round(opening_final, 4),
            "drawer_final_opening_m": round(opening_final, 4),
            "drawer_initial_opening_m": round(opening_initial, 4),
            "drawer_closed_m": round(opening_initial - opening_final, 4),
            "self_collision_steps": float(stats.get("self_collision_steps", 0.0)),
        }
        if friction_scale is not None:
            metrics["friction_scale"] = round(float(friction_scale), 4)
        return ChoreResult(
            chore_name="close_drawer",
            success=ok,
            duration_s=snap.time_s,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics=metrics,
        )

    def run_walk_and_bimanual_carry(self, plot_path: Path | None = None) -> ChoreResult:
        """Walk forward up to counter, grasp 0.35 kg laundry box bimanually, and lift it."""
        snap = self.env.reset(pelvis_x_offset=-0.12)
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        self.gait.reset()
        logger = TelemetryLogger()
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

        x_start = float(snap.robot_obs.pelvis_pos[0])
        box_init = snap.laundry_pos.copy()

        # 1. Walk forward up to counter (~1.85 s)
        walk_steps = int(round(1.85 / self.env.engine.dt))
        for k in range(walk_steps):
            o = snap.robot_obs
            st = self.est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)
            q_c, dq_c, kp, kd, t_ff = self.gait.step(o.time_s, o.q, o.dq, o.imu_gyro, st, vx_cmd=0.11)
            snap = self.env.step_pd(q_c, dq_c, kp, kd, t_ff)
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

        walk_dx = float(snap.robot_obs.pelvis_pos[0]) - x_start

        # 2. Settle double-support standing in front of counter
        q_cur = snap.robot_obs.q.copy()
        q_stand = self.kin.default_q.copy()
        self._set_gripper(q_stand, "left", 0.025)
        self._set_gripper(q_stand, "right", 0.025)
        snap = self._run_interpolated_phase(snap, q_cur, q_stand, 0.5, logger=logger, stats=stats)

        # 3. High pre-reach clearing counter edge
        wp = 0.28
        box_now = snap.laundry_pos.copy()
        p_l_pre = self._world_to_pelvis(snap, np.array([snap.robot_obs.pelvis_pos[0] + 0.22, 0.16, 0.92]))
        p_r_pre = self._world_to_pelvis(snap, np.array([snap.robot_obs.pelvis_pos[0] + 0.22, -0.16, 0.92]))
        q_pre = self._plan_arm_pose(q_stand, "left", p_l_pre, R_PALM_FORWARD, waist_pitch=wp)
        q_pre = self._plan_arm_pose(q_pre, "right", p_r_pre, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_stand, q_pre, 0.6, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 4. Flank sides of laundry box (box half-width y=0.085, fingers extend +0.012 inward)
        p_l_wide = self._world_to_pelvis(snap, box_now + np.array([0.015, 0.145, 0.015]))
        p_r_wide = self._world_to_pelvis(snap, box_now + np.array([0.015, -0.145, 0.015]))
        q_wide = self._plan_arm_pose(q_pre, "left", p_l_wide, R_PALM_FORWARD, waist_pitch=wp)
        q_wide = self._plan_arm_pose(q_wide, "right", p_r_wide, R_PALM_FORWARD, waist_pitch=wp)
        snap = self._run_interpolated_phase(snap, q_pre, q_wide, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 5. Squeeze inward bimanually onto sides of laundry box
        p_l_clamp = self._world_to_pelvis(snap, box_now + np.array([0.015, 0.065, 0.015]))
        p_r_clamp = self._world_to_pelvis(snap, box_now + np.array([0.015, -0.065, 0.015]))
        q_clamp = self._plan_arm_pose(q_wide, "left", p_l_clamp, R_PALM_FORWARD, waist_pitch=wp)
        q_clamp = self._plan_arm_pose(q_clamp, "right", p_r_clamp, R_PALM_FORWARD, waist_pitch=wp)
        self._set_gripper(q_clamp, "left", 0.006)
        self._set_gripper(q_clamp, "right", 0.006)
        snap = self._run_interpolated_phase(snap, q_wide, q_clamp, 0.5, com_x_offset_m=0.012, logger=logger, stats=stats)

        # 6. Lift bimanually +0.16 m off counter
        p_l_lift = self._world_to_pelvis(snap, box_now + np.array([0.0, 0.065, 0.165]))
        p_r_lift = self._world_to_pelvis(snap, box_now + np.array([0.0, -0.065, 0.165]))
        q_lift = self._plan_arm_pose(q_clamp, "left", p_l_lift, R_PALM_FORWARD, waist_pitch=0.14)
        q_lift = self._plan_arm_pose(q_lift, "right", p_r_lift, R_PALM_FORWARD, waist_pitch=0.14)
        snap = self._run_interpolated_phase(snap, q_clamp, q_lift, 0.7, com_x_offset_m=0.012, logger=logger, stats=stats)

        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Series 2 Chore: Walk + Bimanual Laundry Carry")

        box_lift_m = float(snap.laundry_pos[2] - box_init[2])
        ok = (
            walk_dx >= 0.06
            and box_lift_m >= 0.05
            and stats["max_tilt_deg"] < 15.0
            and stats["min_pelvis_z_m"] > 0.65
        )
        return ChoreResult(
            chore_name="bimanual_carry_laundry",
            success=ok,
            duration_s=snap.time_s,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={
                "approach_walk_x_m": round(walk_dx, 4),
                "laundry_lift_m": round(box_lift_m, 4),
            },
        )


def serialize_chore_result(res: ChoreResult) -> dict[str, Any]:
    return {
        "ok": res.success,
        "chore": res.chore_name,
        "duration_s": round(res.duration_s, 3),
        "min_pelvis_z_m": round(res.min_pelvis_z_m, 4),
        "max_tilt_deg": round(res.max_tilt_deg, 2),
        "metrics": res.metrics,
    }
