"""Gate 3 physics verification tests for kinematics, state estimation, balance, and gait."""

import mujoco
import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from description.generator import REPO_ROOT
from sim.disturbance import DisturbanceScheduler, PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine
from sim.telemetry import TelemetryLogger


def test_fk_com_jacobian_against_mujoco() -> None:
    kin = HumanoidKinematics()
    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "description" / "mjcf" / "scene.xml"))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(7)

    for _ in range(5):
        q = np.clip(kin.default_q + rng.uniform(-0.25, 0.25, size=kin.nu), kin.q_min, kin.q_max)
        data.qpos[:3] = [0.0, 0.0, 1.0]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)

        assert np.allclose(kin.compute_com(q), data.subtree_com[1] - data.qpos[:3], atol=1e-5)
        for sname, ana_pos in (
            ("left_foot_site", kin.foot_pose("left", q)[0]),
            ("right_foot_site", kin.foot_pose("right", q)[0]),
            ("left_hand_site", kin.hand_pose("left", q)[0]),
            ("right_hand_site", kin.hand_pose("right", q)[0]),
        ):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
            assert np.allclose(ana_pos, data.site_xpos[sid] - data.qpos[:3], atol=1e-5)

        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_site")
        mujoco.mj_jacSite(model, data, jacp, jacr, sid)
        mj_j = np.vstack([jacp[:, 6:12], jacr[:, 6:12]])
        assert np.allclose(kin.compute_leg_jacobian("left", q[:6]), mj_j, atol=1e-5)


def test_ik_twenty_random_targets() -> None:
    kin = HumanoidKinematics()
    rng = np.random.default_rng(123)
    for _ in range(20):
        q_rand = np.clip(kin.default_q + rng.uniform(-0.25, 0.25, size=kin.nu), kin.q_min, kin.q_max)
        p_tgt, r_tgt = kin.foot_pose("left", q_rand)
        _, err = kin.solve_leg_ik("left", p_tgt, r_tgt)
        assert err < 1e-3, f"Leg IK error too large: {err}"

    for _ in range(10):
        q_rand = np.clip(kin.default_q + rng.uniform(-0.30, 0.30, size=kin.nu), kin.q_min, kin.q_max)
        p_hand, _ = kin.hand_pose("right", q_rand)
        _, err_h = kin.solve_arm_ik("right", p_hand, waist_yaw=float(q_rand[kin.jidx["waist_yaw"]]))
        assert err_h < 1e-3, f"Arm IK error too large: {err_h}"


def test_ten_second_standing_and_push_recovery() -> None:
    kin = HumanoidKinematics()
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
    logger = TelemetryLogger()

    obs = eng.reset()
    nominal_z = float(obs.pelvis_pos[2])
    est.reset(init_z=nominal_z, init_rpy=obs.pelvis_rpy)
    tgt = BalanceTargets(q_des=kin.default_q.copy())

    max_tilt_deg = 0.0
    min_pz = 10.0
    total_steps = int(round(10.0 / eng.dt))
    for i in range(total_steps):
        st = est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        q_cmd, dq_cmd, kp, kd, t_ff = ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
        obs = eng.step_pd(q_cmd, dq_cmd, kp, kd, t_ff)
        assert not np.any(np.isnan(obs.q))
        max_tilt_deg = max(max_tilt_deg, float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))))
        min_pz = min(min_pz, float(obs.pelvis_pos[2]))
        if i % eng.decimation == 0:
            logger.log(
                obs.time_s,
                obs.com_pos,
                obs.pelvis_pos,
                obs.pelvis_rpy,
                obs.q,
                obs.dq,
                obs.tau_applied,
                eng.torque_limits,
                obs.left_grf_z,
                obs.right_grf_z,
            )

    png_path = logger.plot_diagnostics(
        REPO_ROOT / "artifacts" / "phase3_balance.png",
        title="Phase 3: 10s Standing Balance & 25N Push Recovery",
    )
    assert png_path.is_file()
    assert min_pz > 0.85 * nominal_z, f"Pelvis dropped too low: {min_pz}"
    assert max_tilt_deg < 15.0, f"Max tilt exceeded 15 deg: {max_tilt_deg}"


def test_closed_loop_lipm_walking() -> None:
    kin = HumanoidKinematics()
    eng = MuJoCoEngine()
    est = FloatingBaseEstimator(kin, dt=eng.dt)
    gait = LIPMGaitPlanner(kin)
    logger = TelemetryLogger()

    obs = eng.reset()
    nominal_z = float(obs.pelvis_pos[2])
    est.reset(init_z=nominal_z, init_rpy=obs.pelvis_rpy)
    gait.reset()

    max_tilt_deg = 0.0
    min_pz = 10.0
    total_steps = int(round(5.0 / eng.dt))
    for i in range(total_steps):
        st = est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        q_cmd, dq_cmd, kp, kd, t_ff = gait.step(obs.time_s, obs.q, obs.dq, obs.imu_gyro, st, vx_cmd=0.12)
        obs = eng.step_pd(q_cmd, dq_cmd, kp, kd, t_ff)
        assert not np.any(np.isnan(obs.q))
        max_tilt_deg = max(max_tilt_deg, float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))))
        min_pz = min(min_pz, float(obs.pelvis_pos[2]))
        if i % eng.decimation == 0:
            logger.log(
                obs.time_s,
                obs.com_pos,
                obs.pelvis_pos,
                obs.pelvis_rpy,
                obs.q,
                obs.dq,
                obs.tau_applied,
                eng.torque_limits,
                obs.left_grf_z,
                obs.right_grf_z,
            )

    png_path = logger.plot_diagnostics(
        REPO_ROOT / "artifacts" / "phase3_gait.png",
        title="Phase 3: Closed-Loop LIPM/ZMP Walking (5s)",
    )
    assert png_path.is_file()
    assert obs.pelvis_pos[0] > 0.30, f"Insufficient forward progress: {obs.pelvis_pos[0]}"
    assert min_pz > 0.85 * nominal_z, f"Pelvis dropped during walk: {min_pz}"
    assert max_tilt_deg < 15.0, f"Tilt exceeded 15 deg during walk: {max_tilt_deg}"
