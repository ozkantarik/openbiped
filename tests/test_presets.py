"""Preset tests for community morphology configs (Desktop Mini-Biped, issue #13)."""

from pathlib import Path

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from description.generator import compute_standing_pelvis_z, generate_all, load_spec
from openbiped.cli import main as cli_main
from scripts.validate_model import validate_model
from sim.disturbance import DisturbanceScheduler, PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine

MINI_SPEC = Path(__file__).resolve().parents[1] / "config" / "mini_biped.yaml"


def test_mini_biped_spec_is_65cm_10kg_and_small_frame() -> None:
    spec = load_spec(MINI_SPEC)
    dims = spec["dimensions"]
    standing_z = compute_standing_pelvis_z(spec)
    height = (
        standing_z
        + dims["waist_offset_z_m"]
        + dims["waist_pitch_offset_z_m"]
        + dims["neck_offset_z_m"]
        + 0.04
        + 2.0 * dims["head_radius_m"]
    )

    assert 0.62 <= height <= 0.68, f"Expected ~65 cm robot, got {height:.3f} m"
    assert abs(spec["robot"]["total_target_mass_kg"] - 10.0) < 1e-6
    assert set(spec["actuator_families"]) == {"QDD_SMALL", "QDD_MICRO"}
    assert {j["family"] for j in spec["joints"]} <= {"QDD_SMALL", "QDD_MICRO"}
    assert len(spec["joints"]) == 32


def test_mini_biped_generates_and_validates(tmp_path: Path) -> None:
    assert cli_main(["validate", "--config", str(MINI_SPEC), "--output", str(tmp_path)]) == 0
    assert (tmp_path / "mjcf" / "scene.xml").is_file()
    assert (tmp_path / "urdf" / "openbiped.urdf").is_file()
    validate_model(MINI_SPEC, tmp_path)


def test_mini_biped_stands_through_25n_push_recovery(tmp_path: Path) -> None:
    generate_all(MINI_SPEC, tmp_path)
    kin = HumanoidKinematics(MINI_SPEC)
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
    eng = MuJoCoEngine(
        scene_path=tmp_path / "mjcf" / "scene.xml",
        spec_path=MINI_SPEC,
        domain_randomizer=dr,
        disturbance=sched,
    )
    est = FloatingBaseEstimator(kin, dt=eng.dt)
    ctrl = WholeBodyBalanceController(kin)

    obs = eng.reset()
    nominal_z = float(obs.pelvis_pos[2])
    est.reset(init_z=nominal_z, init_rpy=obs.pelvis_rpy)
    tgt = BalanceTargets(q_des=kin.default_q.copy())

    max_tilt_deg = 0.0
    min_pz = 10.0
    for _ in range(int(round(10.0 / eng.dt))):
        st = est.update(
            obs.imu_gyro,
            obs.imu_acc,
            obs.q,
            obs.dq,
            obs.left_foot_contacts,
            obs.right_foot_contacts,
        )
        q_cmd, dq_cmd, kp, kd, t_ff = ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
        obs = eng.step_pd(q_cmd, dq_cmd, kp, kd, t_ff)
        assert not np.any(np.isnan(obs.q))
        max_tilt_deg = max(
            max_tilt_deg,
            float(np.degrees(max(abs(obs.pelvis_rpy[0]), abs(obs.pelvis_rpy[1])))),
        )
        min_pz = min(min_pz, float(obs.pelvis_pos[2]))

    assert min_pz > 0.85 * nominal_z, f"Pelvis dropped too low: {min_pz} m"
    assert max_tilt_deg < 15.0, f"Max tilt exceeded 15 deg: {max_tilt_deg}"
