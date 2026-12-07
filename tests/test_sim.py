"""Gate 2 tests for 500 Hz MuJoCo simulation, domain randomization, disturbance, and telemetry."""

from pathlib import Path

import numpy as np

from sim.disturbance import DisturbanceScheduler, PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine
from sim.telemetry import TelemetryLogger


def test_five_second_drop_and_telemetry(tmp_path: Path) -> None:
    engine = MuJoCoEngine()
    obs = engine.reset(keyframe="stand", z_offset=0.04)
    logger = TelemetryLogger()

    total_steps = int(round(5.0 / engine.dt))  # 2500 steps at 500 Hz
    for step in range(total_steps):
        obs = engine.step_pd(engine.default_q)
        if step % engine.decimation == 0:
            logger.log(
                time_s=obs.time_s,
                com_pos=obs.com_pos,
                pelvis_pos=obs.pelvis_pos,
                torso_rpy=obs.pelvis_rpy,
                q=obs.q,
                dq=obs.dq,
                tau=obs.tau_applied,
                tau_limit=engine.torque_limits,
                left_grf_z=obs.left_grf_z,
                right_grf_z=obs.right_grf_z,
            )

    assert not np.any(np.isnan(obs.q))
    assert obs.pelvis_pos[2] > 0.65
    total_grf = obs.left_grf_z + obs.right_grf_z
    expected_weight = 31.1 * 9.81
    assert abs(total_grf - expected_weight) < 40.0, f"Unexpected settled GRF: {total_grf}"

    jsonl = logger.save_jsonl(tmp_path / "drop.jsonl")
    npz = logger.save_npz(tmp_path / "drop.npz")
    png = logger.plot_diagnostics(tmp_path / "drop.png", title="5s Drop Test")
    assert jsonl.stat().st_size > 1000
    assert npz.stat().st_size > 1000
    assert png.stat().st_size > 5000


def test_domain_randomization_and_disturbance() -> None:
    dr1 = DomainRandomizer(DomainRandConfig(enabled=True), seed=42)
    dr2 = DomainRandomizer(DomainRandConfig(enabled=True), seed=42)
    sched = DisturbanceScheduler([PushEvent(start_s=0.1, duration_s=0.1, force_xyz=(0.0, 20.0, 0.0))])

    e1 = MuJoCoEngine(domain_randomizer=dr1, disturbance=sched)
    e2 = MuJoCoEngine(domain_randomizer=dr2, disturbance=sched)
    o1 = e1.reset()
    o2 = e2.reset()
    assert np.allclose(o1.q, o2.q)

    for _ in range(150):  # 0.3s
        o1 = e1.step_pd(e1.default_q)
        o2 = e2.step_pd(e2.default_q)
    assert np.allclose(o1.pelvis_pos, o2.pelvis_pos)
    assert not sched.active_wrenches(0.25)
