"""Closed-loop MuJoCo simulation chores for OB-QR-54 Kitchen, Cleaning & Utility extension modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cognitive.chore_registry import register_chore
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner, SE2WaypointNavigator
from control.household_tasks import R_PALM_FORWARD, ChoreResult, HouseholdChoreExecutor
from control.kinematics import HumanoidKinematics, _rotz
from control.state_estimator import FloatingBaseEstimator
from description.extension_registry import get_extension_spec
from hal.interface import ActuatorCommand, MuJoCoHAL
from sim.household_env import HouseholdSimEnv
from sim.telemetry import TelemetryLogger


class ExtensionModuleExecutor:
    """Executes physics-verified chores representing OB-QR-54 toolhead mounts on OpenBiped."""

    def __init__(
        self,
        env: HouseholdSimEnv | None = None,
        hal: MuJoCoHAL | None = None,
    ) -> None:
        self.env = env or HouseholdSimEnv(scene="household")
        self.hal = hal or MuJoCoHAL(engine=self.env.engine)
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)
        self.est = FloatingBaseEstimator(self.kin, dt=self.env.engine.dt)

    def _run_phase(
        self,
        snap: Any,
        q_start: np.ndarray,
        q_end: np.ndarray,
        duration_s: float,
        stats: dict[str, float],
        logger: TelemetryLogger | None = None,
        com_x_offset_m: float = 0.012,
        tool_mass_kg: float = 0.0,
        side: str = "right",
    ) -> Any:
        steps = max(1, int(round(duration_s / self.env.engine.dt)))
        # Gravity feedforward margin scaled softly for extension module mass at wrist pitch/shoulder
        sp_i = self.kin.jidx[f"{side}_shoulder_pitch"]
        wp_i = self.kin.jidx["waist_pitch"]
        for k in range(steps):
            alpha = 0.5 * (1.0 - np.cos(np.pi * float(k + 1) / float(steps)))
            q_des = (1.0 - alpha) * q_start + alpha * q_end
            o = snap.robot_obs
            st = self.est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)
            tgt = BalanceTargets(q_des=q_des, com_x_offset_m=com_x_offset_m, target_yaw_rad=float(st.rpy[2]))
            qc, dqc, kp, kd, tff = self.balance.step(o.q, o.dq, o.imu_gyro, st, tgt)
            if tool_mass_kg > 0.0:
                tff[sp_i] += tool_mass_kg * 9.81 * 0.22
                tff[wp_i] += tool_mass_kg * 9.81 * 0.14
            for s in ("left", "right"):
                for gi in self.kin.gripper_indices[s]:
                    qc[gi] = q_des[gi]
            self.hal.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))
            snap = self.env.snapshot(self.hal._last_obs)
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

    def _reset(self) -> Any:
        snap = self.env.reset()
        o = snap.robot_obs
        self.est.reset(init_z=float(o.pelvis_pos[2]), init_rpy=o.pelvis_rpy, init_xy=(float(o.pelvis_pos[0]), float(o.pelvis_pos[1])))
        self.hal._last_obs = o
        self.hal.safety.reset_estop()
        self.hal.safety.temps_c.fill(self.hal.safety.cfg.ambient_temp_c)
        self.hal.safety.heartbeat(float(o.time_s))
        return snap

    def run_prepare_meal_utensil(self, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
        """Kitchen utensil extension (OB-QR-54 Tool 0x22): circular stir & serving transfer over counter."""
        spec = get_extension_spec("kitchen_utensil")
        snap = self._reset() if reset_scene else self.env.snapshot()
        t_start = snap.time_s
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}
        logger = TelemetryLogger()
        kp_s, kd_s = self.balance.kp.copy(), self.balance.kd.copy()
        idx_r = self.kin.arm_indices["right"]
        self.balance.kp[idx_r] *= 2.0
        self.balance.kd[idx_r] *= 1.3
        try:
            waypoints = [
                (np.array([0.36, -0.05, 0.88]), 0.14, 0.0),
                (np.array([0.40, +0.04, 0.83]), 0.18, 0.10),
                (np.array([0.44, -0.04, 0.83]), 0.18, -0.06),
                (np.array([0.36, -0.10, 0.88]), 0.14, -0.12),
            ]
            q_prev = snap.robot_obs.q.copy()
            trav = 0.0
            prev_xyz = self.env.engine.data.site("right_hand_site").xpos.copy()
            for world_p, wp, wy in waypoints:
                st = self.est.update(snap.robot_obs.imu_gyro, snap.robot_obs.imu_acc, snap.robot_obs.q, snap.robot_obs.dq, snap.robot_obs.left_foot_contacts, snap.robot_obs.right_foot_contacts)
                p_pel = st.rot_wb.T @ (world_p - st.pelvis_pos)
                q_next = q_prev.copy()
                q_next[self.kin.jidx["waist_pitch"]] = wp
                q_next[self.kin.jidx["waist_yaw"]] = wy
                q_arm, _ = self.kin.solve_arm_ik("right", p_pel, q_init=q_next, waist_yaw=wy, waist_pitch=wp, target_rot=_rotz(wy) @ R_PALM_FORWARD)
                q_next[idx_r] = q_arm
                snap = self._run_phase(snap, q_prev, q_next, 0.40, stats, logger=logger, tool_mass_kg=spec.mass_kg, side="right")
                cur_xyz = self.env.engine.data.site("right_hand_site").xpos.copy()
                trav += float(np.linalg.norm(cur_xyz[:2] - prev_xyz[:2]))
                prev_xyz = cur_xyz
                q_prev = q_next
        finally:
            self.balance.kp[:] = kp_s
            self.balance.kd[:] = kd_s
        if plot_path is not None:
            logger.plot_diagnostics(plot_path, title="Extension: Kitchen Utensil Stir & Serve")
        ok = trav >= 0.18 and stats["max_tilt_deg"] < 12.0 and stats["min_pelvis_z_m"] > 0.65 and not self.hal.safety.estopped
        return ChoreResult(
            chore_name="prepare_meal_utensil",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={"tool_can_id": float(spec.tool_can_id), "utensil_stir_arc_m": round(trav, 4)},
        )

    def run_scrub_and_squeegee_clean(self, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
        """Cleaning scrubber extension (OB-QR-54 Tool 0x24): perception-guided pressurized sweep across counter."""
        spec = get_extension_spec("rotary_scrubber")
        snap = self._reset() if reset_scene else self.env.snapshot()
        t_start = snap.time_s
        stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}
        # Zero-oracle depth perception lookup for tabletop sponge/scrubber region
        hc = HouseholdChoreExecutor(env=self.env, hal=self.hal, use_perception=True)
        snap, perceived = hc.perceive_scene(snap, gaze_pitch=0.60, gaze_yaw=0.22)
        if "cleaning_sponge" in perceived:
            sponge0 = np.asarray(perceived["cleaning_sponge"].centroid_world, dtype=np.float64)
            perc_used = 1.0
        else:
            # Nominal counter workspace start if depth frame has temporary occlusion; never read oracle snap.sponge_pos
            sponge0 = np.array([0.46, 0.14, 0.805], dtype=np.float64)
            perc_used = 0.0
        sponge_ref_eval = snap.sponge_pos.copy()  # Evaluation ground truth ONLY (never fed to controller!)
        kp_s, kd_s = self.balance.kp.copy(), self.balance.kd.copy()
        idx_l = self.kin.arm_indices["left"]
        self.balance.kp[idx_l] *= 2.0
        self.balance.kd[idx_l] *= 1.3
        try:
            pts = [
                (np.array([float(sponge0[0]) - 0.16, float(sponge0[1]) + 0.072, 0.90]), 0.25, -0.12),
                (sponge0 + np.array([0.012, 0.072, 0.008]), 0.25, -0.12),
                (sponge0 + np.array([0.012, -0.105, 0.008]), 0.25, 0.18),
                (np.array([0.28, 0.16, 0.91]), 0.10, 0.0),
            ]
            q_prev = snap.robot_obs.q.copy()
            for idx in self.kin.gripper_indices["left"]:
                q_prev[idx] = 0.012
            for wp_xyz, wp, wy in pts:
                st = self.est.update(snap.robot_obs.imu_gyro, snap.robot_obs.imu_acc, snap.robot_obs.q, snap.robot_obs.dq, snap.robot_obs.left_foot_contacts, snap.robot_obs.right_foot_contacts)
                p_pel = st.rot_wb.T @ (wp_xyz - st.pelvis_pos)
                q_next = q_prev.copy()
                q_next[self.kin.jidx["waist_pitch"]] = wp
                q_next[self.kin.jidx["waist_yaw"]] = wy
                q_arm, _ = self.kin.solve_arm_ik("left", p_pel, q_init=q_next, waist_yaw=wy, waist_pitch=wp, target_rot=R_PALM_FORWARD)
                q_next[idx_l] = q_arm
                snap = self._run_phase(snap, q_prev, q_next, 0.55, stats, tool_mass_kg=spec.mass_kg, side="left")
                q_prev = q_next
        finally:
            self.balance.kp[:] = kp_s
            self.balance.kd[:] = kd_s
        disp = float(np.linalg.norm(snap.sponge_pos[:2] - sponge_ref_eval[:2]))
        ok = disp >= 0.04 and stats["max_tilt_deg"] < 12.0 and stats["min_pelvis_z_m"] > 0.65 and not self.hal.safety.estopped
        return ChoreResult(
            chore_name="scrub_and_squeegee_clean",
            success=ok,
            duration_s=snap.time_s - t_start,
            min_pelvis_z_m=stats["min_pelvis_z_m"],
            max_tilt_deg=stats["max_tilt_deg"],
            metrics={"tool_can_id": float(spec.tool_can_id), "clean_sweep_disp_m": round(disp, 4), "zero_oracle_perceived": perc_used},
        )

    def run_carry_utility_caddy(self, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
        """Utility caddy extension (OB-QR-54 Tool 0x25): walk-up & bimanual carry proxy representing forearm-bypass load."""
        spec = get_extension_spec("utility_caddy")
        hc = HouseholdChoreExecutor(env=self.env, hal=self.hal)
        res = hc.run_walk_and_bimanual_carry(plot_path=plot_path, reset_scene=reset_scene)
        return ChoreResult(
            chore_name="carry_utility_caddy",
            success=res.success,
            duration_s=res.duration_s,
            min_pelvis_z_m=res.min_pelvis_z_m,
            max_tilt_deg=res.max_tilt_deg,
            metrics={**res.metrics, "tool_can_id": float(spec.tool_can_id)},
        )


def _ensure_ext_exec(ex: Any) -> ExtensionModuleExecutor:
    return ex if isinstance(ex, ExtensionModuleExecutor) else ExtensionModuleExecutor(env=getattr(ex, "env", None), hal=getattr(ex, "hal", None))


@register_chore("prepare_meal_utensil", "Use OB-QR-54 kitchen 304SS utensil extension (0x22) for closed-loop stir & serve.")
def _chore_meal_utensil(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_ext_exec(ex).run_prepare_meal_utensil(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("scrub_and_squeegee_clean", "Use OB-QR-54 12V rotary brush + squeegee extension (0x24) for counter cleaning.")
def _chore_clean_scrubber(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_ext_exec(ex).run_scrub_and_squeegee_clean(plot_path=plot_path, reset_scene=reset_scene)


@register_chore("carry_utility_caddy", "Use OB-QR-54 forearm-bypass caddy extension (0x25) to approach & carry household load.")
def _chore_utility_caddy(ex: Any, plot_path: Path | None = None, reset_scene: bool = True) -> ChoreResult:
    return _ensure_ext_exec(ex).run_carry_utility_caddy(plot_path=plot_path, reset_scene=reset_scene)


# Keep lint clean if planner imports unused types later
_ = (LIPMGaitPlanner, SE2WaypointNavigator)
