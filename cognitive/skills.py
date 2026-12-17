"""Deterministic high-level cognitive motion primitives backed by HAL and classical control."""

from __future__ import annotations

from typing import Any

import numpy as np

from cognitive.behavior_tree import BehaviorArbiter, RobotMode
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL, RobotHAL


class CognitiveSkillExecutor:
    """Executes bounded motion primitives over RobotHAL."""

    def __init__(self, hal: RobotHAL | None = None) -> None:
        self.hal = hal or MuJoCoHAL()
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)
        self.gait = LIPMGaitPlanner(self.kin)
        self.est = FloatingBaseEstimator(self.kin, dt=0.002)
        s0 = self.hal.read_sensors()
        self.est.reset(init_z=s0.pelvis_z, init_rpy=s0.pelvis_rpy)
        self.arbiter = BehaviorArbiter()

    def get_state(self) -> dict[str, Any]:
        s = self.hal.read_sensors()
        return {
            "ok": True,
            "mode": self.arbiter.mode.value,
            "timestamp_s": round(s.timestamp_s, 4),
            "pelvis_z_m": round(s.pelvis_z, 4),
            "pelvis_rpy_deg": [round(float(np.degrees(v)), 2) for v in s.pelvis_rpy],
            "left_contact_n": round(float(np.sum(s.foot_contacts_left)), 2),
            "right_contact_n": round(float(np.sum(s.foot_contacts_right)), 2),
            "max_motor_temp_c": round(float(np.max(s.motor_temps_c)), 2),
            "estopped": s.estopped,
        }

    def _run_balance_loop(self, targets: BalanceTargets, duration_s: float) -> None:
        steps = max(1, int(round(duration_s / 0.002)))
        for _ in range(steps):
            s = self.hal.read_sensors()
            st = self.est.update(s.imu_gyro, s.imu_acc, s.q, s.dq, s.foot_contacts_left, s.foot_contacts_right)
            q_c, dq_c, kp, kd, t_ff = self.balance.step(s.q, s.dq, s.imu_gyro, st, targets)
            self.hal.write_commands(ActuatorCommand(q_des=q_c, dq_des=dq_c, kp=kp, kd=kd, t_ff=t_ff))
            if self.hal.read_sensors().estopped:
                self.arbiter.mode = RobotMode.ESTOPPED
                break

    def stand(self, duration_s: float = 0.5) -> dict[str, Any]:
        s = self.hal.read_sensors()
        dec = self.arbiter.check_preconditions("stand", s, duration_s=duration_s)
        if not dec.allowed:
            return {"ok": False, "error": dec.reason, "state": self.get_state()}
        self.arbiter.mode = RobotMode.STANDING
        self._run_balance_loop(BalanceTargets(q_des=self.kin.default_q.copy()), min(max(duration_s, 0.1), 5.0))
        if self.hal.read_sensors().estopped:
            self.arbiter.mode = RobotMode.ESTOPPED
            return {"ok": False, "error": "E-stop triggered during stand", "state": self.get_state()}
        return {"ok": True, "action": "stand", "state": self.get_state()}

    def walk_velocity(
        self,
        vx: float = 0.12,
        vy: float = 0.0,
        wz: float = 0.0,
        duration_s: float = 1.5,
        pelvis_z_m: float | None = None,
    ) -> dict[str, Any]:
        s = self.hal.read_sensors()
        dec = self.arbiter.check_preconditions(
            "walk_velocity", s, vx=vx, vy=vy, wz=wz, duration_s=duration_s, pelvis_z_m=pelvis_z_m
        )
        if not dec.allowed:
            return {"ok": False, "error": dec.reason, "state": self.get_state()}

        self.arbiter.mode = RobotMode.WALKING
        self.gait.reset()
        t0 = s.timestamp_s
        steps = max(1, int(round(duration_s / 0.002)))
        for _ in range(steps):
            cur = self.hal.read_sensors()
            st = self.est.update(cur.imu_gyro, cur.imu_acc, cur.q, cur.dq, cur.foot_contacts_left, cur.foot_contacts_right)
            q_c, dq_c, kp, kd, t_ff = self.gait.step(
                cur.timestamp_s - t0,
                cur.q,
                cur.dq,
                cur.imu_gyro,
                st,
                vx_cmd=vx,
                vy_cmd=vy,
                wz_cmd=wz,
                pelvis_z_m=pelvis_z_m,
            )
            self.hal.write_commands(ActuatorCommand(q_des=q_c, dq_des=dq_c, kp=kp, kd=kd, t_ff=t_ff))
            if self.hal.read_sensors().estopped:
                self.arbiter.mode = RobotMode.ESTOPPED
                return {"ok": False, "error": "E-stop triggered during walk", "state": self.get_state()}
        self.arbiter.mode = RobotMode.STANDING
        return {"ok": True, "action": "walk_velocity", "cmd": [vx, vy, wz, pelvis_z_m], "state": self.get_state()}

    def point_hand(self, side: str = "right", target_xyz: list[float] | None = None, duration_s: float = 0.6) -> dict[str, Any]:
        tgt = [0.28, -0.18 if side == "right" else 0.18, 0.22] if target_xyz is None else target_xyz
        s = self.hal.read_sensors()
        dec = self.arbiter.check_preconditions("point_hand", s, side=side, target_xyz=tgt, duration_s=duration_s)
        if not dec.allowed:
            return {"ok": False, "error": dec.reason, "state": self.get_state()}

        self.arbiter.mode = RobotMode.POINTING
        q_des = self.kin.default_q.copy()
        q_arm, ik_err = self.kin.solve_arm_ik(side, np.asarray(tgt, dtype=np.float64), q_init=s.q)
        q_des[self.kin.arm_indices[side]] = q_arm
        self._run_balance_loop(BalanceTargets(q_des=q_des), min(max(duration_s, 0.1), 3.0))
        if self.hal.read_sensors().estopped:
            self.arbiter.mode = RobotMode.ESTOPPED
            return {"ok": False, "error": "E-stop triggered during point_hand", "state": self.get_state()}
        self.arbiter.mode = RobotMode.STANDING
        return {"ok": True, "action": "point_hand", "side": side, "ik_error_m": round(ik_err, 6), "state": self.get_state()}

    def crouch(self, depth_m: float = 0.08, duration_s: float = 0.6) -> dict[str, Any]:
        s = self.hal.read_sensors()
        dec = self.arbiter.check_preconditions("crouch", s, depth_m=depth_m, duration_s=duration_s)
        if not dec.allowed:
            return {"ok": False, "error": dec.reason, "state": self.get_state()}

        self.arbiter.mode = RobotMode.CROUCHING
        q_des = self.kin.default_q.copy()
        z_foot = -(0.7438 - depth_m)
        for side, sign in (("left", 1.0), ("right", -1.0)):
            p_tgt = np.array([0.020, sign * 0.105, z_foot], dtype=np.float64)
            q_leg, _ = self.kin.solve_leg_ik(side, p_tgt, np.eye(3), q_init=s.q)
            q_des[self.kin.leg_indices[side]] = q_leg
        self._run_balance_loop(BalanceTargets(q_des=q_des), min(max(duration_s, 0.1), 3.0))
        if self.hal.read_sensors().estopped:
            self.arbiter.mode = RobotMode.ESTOPPED
            return {"ok": False, "error": "E-stop triggered during crouch", "state": self.get_state()}
        return {"ok": True, "action": "crouch", "depth_m": depth_m, "state": self.get_state()}

    def emergency_stop(self, reason: str = "mcp_emergency_stop") -> dict[str, Any]:
        self.hal.estop(reason)
        self.arbiter.mode = RobotMode.ESTOPPED
        # Dispatch one step so damping takes effect immediately
        s = self.hal.read_sensors()
        self.hal.write_commands(
            ActuatorCommand(
                q_des=s.q,
                dq_des=np.zeros_like(s.dq),
                kp=np.zeros_like(s.q),
                kd=np.full_like(s.q, 4.0),
                t_ff=np.zeros_like(s.q),
            )
        )
        return {"ok": True, "action": "emergency_stop", "reason": reason, "state": self.get_state()}
