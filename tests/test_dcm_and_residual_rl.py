"""Series 3 tests for Capture-Point (DCM) gait, SE(2) docking, and 14-DoF Residual ONNX RL."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from control.gait_planner import LIPMGaitPlanner, SE2WaypointNavigator
from control.kinematics import HumanoidKinematics
from control.policy_runner import ResidualONNXRunner
from control.state_estimator import FloatingBaseEstimator
from learning.residual_env import ResidualEnvConfig, ResidualLocomotionEnv
from learning.vec_ppo import VecPPOConfig, VecResidualPPOTrainer, export_residual_onnx
from sim.disturbance import DisturbanceScheduler, PushEvent
from sim.engine import MuJoCoEngine


def test_dcm_walk_and_se2_navigator() -> None:
    kin = HumanoidKinematics()
    # Verify Capture-Point walking tracks velocity with tight < 8.5 deg tilt
    eng = MuJoCoEngine()
    est = FloatingBaseEstimator(kin, dt=eng.dt)
    gait = LIPMGaitPlanner(kin)
    obs = eng.reset()
    est.reset(init_z=float(obs.pelvis_pos[2]), init_rpy=obs.pelvis_rpy)
    gait.reset()
    max_tilt = 0.0
    min_z = 10.0
    for _ in range(int(round(5.0 / eng.dt))):
        st = est.update(obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts)
        qc, dqc, kp, kd, tff = gait.step(obs.time_s, obs.q, obs.dq, obs.imu_gyro, st, vx_cmd=0.12)
        obs = eng.step_pd(qc, dqc, kp, kd, tff)
        max_tilt = max(max_tilt, float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))))
        min_z = min(min_z, float(obs.pelvis_pos[2]))
    assert obs.pelvis_pos[0] > 0.45
    assert max_tilt < 8.5, f"DCM walk tilt exceeded 8.5 deg: {max_tilt:.2f}"
    assert min_z > 0.68

    # Verify SE2WaypointNavigator navigates from (-0.28, +0.08, -10 deg) toward (0, 0, 0)
    nav = SE2WaypointNavigator()
    eng2 = MuJoCoEngine(disturbance=DisturbanceScheduler([PushEvent(start_s=2.0, duration_s=0.1, force_xyz=(0.0, 10.0, 0.0))]))
    est2 = FloatingBaseEstimator(kin, dt=eng2.dt)
    gait2 = LIPMGaitPlanner(kin)
    obs2 = eng2.reset()
    hy = 0.5 * float(np.radians(-10.0))
    eng2.data.qpos[0] = -0.28
    eng2.data.qpos[1] = 0.08
    eng2.data.qpos[3:7] = [np.cos(hy), 0.0, 0.0, np.sin(hy)]
    import mujoco

    mujoco.mj_forward(eng2.model, eng2.data)
    obs2 = eng2.observe()
    est2.reset(init_z=float(obs2.pelvis_pos[2]), init_rpy=obs2.pelvis_rpy, init_xy=(-0.28, 0.08))
    gait2.reset(init_yaw_rad=float(np.radians(-10.0)))

    for _ in range(int(round(4.5 / eng2.dt))):
        st2 = est2.update(obs2.imu_gyro, obs2.imu_acc, obs2.q, obs2.dq, obs2.left_foot_contacts, obs2.right_foot_contacts)
        (vx, vy, wz), _ = nav.compute_velocity_command(st2, 0.0, 0.0, 0.0)
        qc, dqc, kp, kd, tff = gait2.step(obs2.time_s, obs2.q, obs2.dq, obs2.imu_gyro, st2, vx_cmd=vx, vy_cmd=vy, wz_cmd=wz)
        obs2 = eng2.step_pd(qc, dqc, kp, kd, tff)
    assert np.hypot(obs2.pelvis_pos[0], obs2.pelvis_pos[1]) < 0.14
    assert obs2.pelvis_pos[2] > 0.68


def test_residual_14dof_env_vec_ppo_and_onnx(tmp_path: Path) -> None:
    env = ResidualLocomotionEnv(ResidualEnvConfig(episode_duration_s=1.5, domain_rand=False), seed=5)
    obs, _ = env.reset()
    assert obs.shape == (57,)
    assert env.action_dim == 14
    next_obs, rew, term, trunc, info = env.step(np.zeros(14))
    assert next_obs.shape == (57,)
    assert np.isfinite(rew) and not term and not trunc
    assert info["pelvis_z"] > 0.65

    trainer = VecResidualPPOTrainer(
        env_cfg=ResidualEnvConfig(episode_duration_s=1.5, domain_rand=True),
        ppo_cfg=VecPPOConfig(seed=13, num_workers=2, steps_per_worker=32, num_updates=2, minibatch_size=16, ppo_epochs=2),
    )
    res = trainer.train()
    assert np.isfinite(res["final_step_reward"])

    onnx_path = export_residual_onnx(trainer, tmp_path / "residual_walk.onnx")
    assert onnx_path.is_file()

    runner = ResidualONNXRunner(onnx_path)
    stats = runner.run_sim_rollout(duration_s=3.0, cmd=(0.14, 0.0, 0.0), domain_rand=True, seed=9)
    assert stats["mean_inference_ms"] < 1.5
    assert stats["min_pelvis_z"] > 0.65
    assert stats["max_tilt_deg"] < 14.0
