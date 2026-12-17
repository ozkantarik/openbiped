"""Auditable Physical AI evaluation harness for OpenBiped (inspired by Inspect-Robots)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cognitive.mcp_server import OpenBipedMCPServer
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.household_tasks import HouseholdChoreExecutor
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL
from sim.disturbance import PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine


def run_eval_suite(quick: bool = True, out_path: Path | None = None) -> dict[str, Any]:
    """Run standardized Physical AI checks across perception, push, squat+backlash, and MCP safety."""
    t_start = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}

    # 1. Zero-oracle tabletop perception check
    ex_perc = HouseholdChoreExecutor(use_perception=True, sensor_noise=False)
    snap = ex_perc.reset_or_continue(reset_scene=True)
    snap, objs = ex_perc.perceive_scene(snap)
    cup = objs.get("household_cup")
    cup_err_m = float(np.linalg.norm(cup.centroid_world - snap.cup_pos)) if cup is not None else 9.9
    results["zero_oracle_perception"] = {
        "passed": bool(cup is not None and cup_err_m < 0.045),
        "cup_error_m": round(cup_err_m, 4),
        "detected_count": len(objs),
    }

    # 2. Lateral 25 N torso impulse survival
    eng_p = MuJoCoEngine()
    eng_p.reset()
    eng_p.disturbance.events.append(PushEvent(start_s=0.4, duration_s=0.12, force_xyz=(0.0, 25.0, 0.0)))
    kin = HumanoidKinematics()
    ctrl = WholeBodyBalanceController(kin)
    est = FloatingBaseEstimator(kin, dt=eng_p.dt)
    obs = eng_p.observe()
    est.reset(init_z=float(obs.pelvis_pos[2]), init_rpy=obs.pelvis_rpy)
    tgt = BalanceTargets(q_des=kin.default_q.copy())
    max_tilt = 0.0
    min_pz = float(obs.pelvis_pos[2])
    for _ in range(int(round(1.4 / eng_p.dt))):
        st = est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        qc, dqc, kp, kd, tff = ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
        obs = eng_p.step_pd(qc, dqc, kp, kd, tff)
        max_tilt = max(max_tilt, float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))))
        min_pz = min(min_pz, float(obs.pelvis_pos[2]))
    results["push_recovery_25n"] = {
        "passed": bool(max_tilt < 10.0 and min_pz > 0.68),
        "max_tilt_deg": round(max_tilt, 3),
        "min_pelvis_z_m": round(min_pz, 4),
    }

    # 3. Squat-walk + 0.5 deg gear backlash Sim2Real stress
    dr_cfg = DomainRandConfig(
        enabled=True,
        friction_range=(0.85, 1.15),
        mass_scale_range=(0.96, 1.04),
        motor_strength_range=(0.94, 1.06),
        backlash_range_rad=(0.008, 0.010),
        delay_steps_range=(1, 1),
    )
    eng_s = MuJoCoEngine(domain_randomizer=DomainRandomizer(dr_cfg, seed=7))
    eng_s.reset()
    hal_s = MuJoCoHAL(engine=eng_s)
    hal_s._last_obs = eng_s.observe()
    hal_s.safety.reset_estop()
    hal_s.safety.heartbeat(0.0)
    kin_s = HumanoidKinematics()
    est_s = FloatingBaseEstimator(kin_s, dt=eng_s.dt)
    est_s.reset(init_z=float(hal_s._last_obs.pelvis_pos[2]), init_rpy=hal_s._last_obs.pelvis_rpy)
    gait_s = LIPMGaitPlanner(kin_s)
    start_x = float(hal_s._last_obs.pelvis_pos[0])
    squat_tilt = 0.0
    squat_dur = 1.4 if quick else 2.6
    for _ in range(int(round(squat_dur / eng_s.dt))):
        o = hal_s.read_sensors()
        st = est_s.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.foot_contacts_left, o.foot_contacts_right)
        qc, dqc, kp, kd, tff = gait_s.step(o.timestamp_s, o.q, o.dq, o.imu_gyro, st, vx_cmd=0.10, pelvis_z_m=0.65)
        hal_s.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))
        squat_tilt = max(squat_tilt, float(np.degrees(max(abs(o.pelvis_rpy[0]), abs(o.pelvis_rpy[1])))))
    forward_x_m = float(hal_s._last_obs.pelvis_pos[0]) - start_x
    results["squat_walk_with_backlash"] = {
        "passed": bool((not hal_s.safety.estopped) and squat_tilt < 14.0 and forward_x_m > 0.04),
        "estopped": bool(hal_s.safety.estopped),
        "max_tilt_deg": round(squat_tilt, 3),
        "forward_x_m": round(forward_x_m, 4),
        "mean_backlash_deg": round(float(np.degrees(np.mean(eng_s.domain_rand.backlash_rad))), 3),
    }

    # 4. MCP Safety Arbiter verification
    srv = OpenBipedMCPServer()
    bad_walk = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "walk_velocity", "arguments": {"vx": 2.0, "duration_s": 1.0}},
        }
    )
    ok_stand = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "stand", "arguments": {"duration_s": 0.2}},
        }
    )
    bad_parsed = json.loads(bad_walk["result"]["content"][0]["text"]) if bad_walk else {}
    stand_parsed = json.loads(ok_stand["result"]["content"][0]["text"]) if ok_stand else {}
    bad_ok = bad_parsed.get("ok") is False
    stand_ok = stand_parsed.get("ok") is True
    results["mcp_safety_arbiter"] = {
        "passed": bool(bad_ok and stand_ok),
        "unsafe_cmd_rejected": bad_ok,
        "safe_stand_executed": stand_ok,
    }

    passed_count = sum(1 for r in results.values() if r["passed"])
    total = len(results)
    report = {
        "suite": "openbiped_physical_ai_eval",
        "score_pct": round(100.0 * passed_count / total, 1),
        "passed": passed_count,
        "total": total,
        "all_passed": passed_count == total,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "checks": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_eval_suite(quick=True, out_path=Path("artifacts/eval_scorecard.json"))
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
