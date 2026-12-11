"""Master benchmark script measuring Series 2 IK, balance, walking, ONNX, and household chores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.household_tasks import HouseholdChoreExecutor
from control.kinematics import HumanoidKinematics
from control.policy_runner import ONNXPolicyRunner
from control.state_estimator import FloatingBaseEstimator
from description.generator import REPO_ROOT
from sim.disturbance import DisturbanceScheduler, PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine


def run_benchmarks() -> dict[str, float]:
    kin = HumanoidKinematics()

    # 1. IK accuracy across 20 random targets
    rng = np.random.default_rng(123)
    ik_errs = []
    for _ in range(20):
        q_rand = np.clip(kin.default_q + rng.uniform(-0.25, 0.25, size=kin.nu), kin.q_min, kin.q_max)
        p_tgt, r_tgt = kin.foot_pose("left", q_rand)
        _, err = kin.solve_leg_ik("left", p_tgt, r_tgt)
        ik_errs.append(err)

    # 2. 10s standing balance + 25 N lateral & frontal push recovery
    dr = DomainRandomizer(
        DomainRandConfig(
            enabled=True,
            friction_range=(1.0, 1.0),
            mass_scale_range=(1.0, 1.0),
            motor_strength_range=(1.0, 1.0),
            delay_steps_range=(0, 0),
        ),
        seed=1,
    )
    sched = DisturbanceScheduler(
        [
            PushEvent(start_s=2.0, duration_s=0.1, force_xyz=(0.0, 25.0, 0.0)),
            PushEvent(start_s=5.0, duration_s=0.1, force_xyz=(25.0, 0.0, 0.0)),
        ]
    )
    eng = MuJoCoEngine(domain_randomizer=dr, disturbance=sched)
    est = FloatingBaseEstimator(kin, dt=eng.dt)
    ctrl = WholeBodyBalanceController(kin)
    obs = eng.reset()
    est.reset(init_z=float(obs.pelvis_pos[2]), init_rpy=obs.pelvis_rpy)
    tgt = BalanceTargets(q_des=kin.default_q.copy())
    stand_max_tilt = 0.0
    stand_min_z = 10.0
    for _ in range(int(round(10.0 / eng.dt))):
        st = est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        q_c, dq_c, kp, kd, t_ff = ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
        obs = eng.step_pd(q_c, dq_c, kp, kd, t_ff)
        stand_max_tilt = max(stand_max_tilt, float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))))
        stand_min_z = min(stand_min_z, float(obs.pelvis_pos[2]))

    # 3. 5s closed-loop LIPM walking
    eng_w = MuJoCoEngine()
    est_w = FloatingBaseEstimator(kin, dt=eng_w.dt)
    gait = LIPMGaitPlanner(kin)
    obs_w = eng_w.reset()
    est_w.reset(init_z=float(obs_w.pelvis_pos[2]), init_rpy=obs_w.pelvis_rpy)
    gait.reset()
    walk_max_tilt = 0.0
    walk_min_z = 10.0
    for _ in range(int(round(5.0 / eng_w.dt))):
        st_w = est_w.update(obs_w.imu_gyro, obs_w.imu_acc, obs_w.q, obs_w.dq, obs_w.left_foot_contacts, obs_w.right_foot_contacts)
        q_c, dq_c, kp, kd, t_ff = gait.step(obs_w.time_s, obs_w.q, obs_w.dq, obs_w.imu_gyro, st_w, vx_cmd=0.12)
        obs_w = eng_w.step_pd(q_c, dq_c, kp, kd, t_ff)
        walk_max_tilt = max(walk_max_tilt, float(np.degrees(max(abs(obs_w.pelvis_rpy[0]), abs(obs_w.pelvis_rpy[1])))))
        walk_min_z = min(walk_min_z, float(obs_w.pelvis_pos[2]))

    # 4. ONNX 50 Hz inference latency (32 DoF)
    onnx_path = REPO_ROOT / "artifacts" / "openbiped_policy.onnx"
    runner = ONNXPolicyRunner(onnx_path)
    onnx_stats = runner.run_sim_rollout(duration_s=5.0, cmd=(0.2, 0.0, 0.0))

    # 5. Series 2 Household Chores
    ex = HouseholdChoreExecutor()
    cup = ex.run_pick_and_place_cup()
    wipe = ex.run_wipe_table()
    drawer = ex.run_open_drawer()
    drawer_close = ex.run_close_drawer()
    bimanual = ex.run_walk_and_bimanual_carry()

    metrics = {
        "dof": kin.nu,
        "ik_max_error_m": float(max(ik_errs)),
        "ik_mean_error_m": float(np.mean(ik_errs)),
        "stand_duration_s": 10.0,
        "stand_push_impulse_ns": 2.5,
        "stand_min_pelvis_z_m": float(stand_min_z),
        "stand_max_tilt_deg": float(stand_max_tilt),
        "walk_duration_s": 5.0,
        "walk_forward_x_m": float(obs_w.pelvis_pos[0]),
        "walk_min_pelvis_z_m": float(walk_min_z),
        "walk_max_tilt_deg": float(walk_max_tilt),
        "onnx_mean_latency_ms": float(onnx_stats["mean_inference_ms"]),
        "onnx_p95_latency_ms": float(onnx_stats["p95_inference_ms"]),
        "chore_cup_lift_m": cup.metrics["cup_lift_m"],
        "chore_cup_transport_y_m": cup.metrics["cup_lateral_transport_m"],
        "chore_cup_grip_n": cup.metrics["gripper_contact_n"],
        "chore_wipe_disp_m": wipe.metrics["sponge_wipe_displacement_m"],
        "chore_drawer_open_m": drawer.metrics["drawer_opening_m"],
        "chore_drawer_close_initial_m": drawer_close.metrics["drawer_initial_opening_m"],
        "chore_drawer_close_final_m": drawer_close.metrics["drawer_final_opening_m"],
        "chore_drawer_close_max_tilt_deg": float(drawer_close.max_tilt_deg),
        "chore_bimanual_walk_x_m": bimanual.metrics["approach_walk_x_m"],
        "chore_bimanual_lift_m": bimanual.metrics["laundry_lift_m"],
    }
    out_json = Path(REPO_ROOT / "artifacts" / "benchmark_metrics.json")
    out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run_benchmarks()
