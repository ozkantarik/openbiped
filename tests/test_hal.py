"""Gate 5 tests for CAN-FD bit-packing, SafetySupervisor, HAL swap, and ROS 2 bridge."""

import math

import numpy as np

from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from hal.can_protocol import (
    decode_mit_command,
    decode_mit_state,
    encode_mit_command,
    encode_mit_state,
)
from hal.interface import ActuatorCommand, MockCANBusHAL, MuJoCoHAL, RobotHAL
from hal.ros2_bridge import ROS2Bridge
from hal.safety import SafetySupervisor


def test_can_fd_mit_bit_packing_roundtrip() -> None:
    kin = HumanoidKinematics()
    for cid in range(1, kin.nu + 1):
        p, v, kp, kd, t = -0.75 + 0.05 * cid, 2.5, 180.0, 9.5, -24.5 + cid
        frame = encode_mit_command(cid, p, v, kp, kd, t)
        assert len(frame.data) == 8
        p2, v2, kp2, kd2, t2 = decode_mit_command(frame)
        assert abs(p2 - p) < 5e-4
        assert abs(v2 - v) < 0.02
        assert abs(kp2 - kp) < 0.15
        assert abs(kd2 - kd) < 0.02
        assert abs(t2 - t) < 0.08

        s_frame = encode_mit_state(cid, p, v, t, temp_c=52.0)
        cid2, ps, vs, ts, tc = decode_mit_state(s_frame)
        assert cid2 == cid
        assert abs(ps - p) < 5e-4
        assert abs(vs - v) < 0.02
        assert abs(ts - t) < 0.08
        assert abs(tc - 52.0) <= 1.0


def test_safety_supervisor_clamping_thermal_watchdog_estop() -> None:
    sup = SafetySupervisor()
    n = sup.nu
    q_meas = np.zeros(n)
    dq_meas = np.zeros(n)
    rpy = np.zeros(3)

    # 1. Joint position and torque clamping
    q_s, dq_s, _, _, t_s = sup.filter_command(
        q_des=np.full(n, 9.0),
        dq_des=np.full(n, 100.0),
        kp=np.full(n, 200.0),
        kd=np.full(n, 5.0),
        t_ff=np.full(n, 500.0),
        q_meas=q_meas,
        dq_meas=dq_meas,
        pelvis_rpy=rpy,
        pelvis_z=0.74,
        now_s=0.0,
    )
    assert np.all(q_s <= sup.q_max)
    assert np.all(dq_s <= sup.vel_max)
    assert np.all(np.abs(t_s) <= sup.peak_torque + 1e-6)

    # 2. Thermal derating reduces effective torque limits
    sup.temps_c[:] = 100.0
    derated = sup.effective_torque_limits()
    assert np.all(derated < sup.peak_torque)
    sup.temps_c[:] = 25.0

    # 3. Watchdog heartbeat timeout (> 20 ms) -> safe damping mode (kp=0, kd=safe_damping, t_ff=0)
    _, dq_w, kp_w, kd_w, t_w = sup.filter_command(
        q_des=np.zeros(n),
        dq_des=np.zeros(n),
        kp=np.full(n, 200.0),
        kd=np.full(n, 10.0),
        t_ff=np.full(n, 10.0),
        q_meas=q_meas,
        dq_meas=dq_meas,
        pelvis_rpy=rpy,
        pelvis_z=0.74,
        now_s=0.030,
        refresh_heartbeat=False,
    )
    assert sup.watchdog_tripped
    assert np.allclose(kp_w, 0.0)
    assert np.allclose(t_w, 0.0)
    assert np.allclose(kd_w, sup.cfg.safe_damping_kd)

    # 4. Tilt E-stop latches and requires explicit manual reset
    sup.filter_command(
        q_des=np.zeros(n),
        dq_des=np.zeros(n),
        kp=np.full(n, 100.0),
        kd=np.full(n, 5.0),
        t_ff=np.zeros(n),
        q_meas=q_meas,
        dq_meas=dq_meas,
        pelvis_rpy=np.array([math.radians(55.0), 0.0, 0.0]),
        pelvis_z=0.74,
        now_s=0.040,
        refresh_heartbeat=True,
    )
    assert sup.estopped
    # Even when upright again, remains latched until reset_estop()
    _, _, kp_l, _, _ = sup.filter_command(
        q_des=np.zeros(n),
        dq_des=np.zeros(n),
        kp=np.full(n, 100.0),
        kd=np.full(n, 5.0),
        t_ff=np.zeros(n),
        q_meas=q_meas,
        dq_meas=dq_meas,
        pelvis_rpy=np.zeros(3),
        pelvis_z=0.74,
        now_s=0.042,
    )
    assert sup.estopped and np.allclose(kp_l, 0.0)
    sup.reset_estop()
    assert not sup.estopped


def _run_controller_on_hal(hal: RobotHAL, steps: int) -> None:
    kin = HumanoidKinematics()
    ctrl = WholeBodyBalanceController(kin)
    est = FloatingBaseEstimator(kin, dt=0.002)
    s0 = hal.read_sensors()
    est.reset(init_z=s0.pelvis_z, init_rpy=s0.pelvis_rpy)
    tgt = BalanceTargets(q_des=kin.default_q.copy())
    for _ in range(steps):
        st = hal.read_sensors()
        est_state = est.update(
            st.imu_gyro, st.imu_acc, st.q, st.dq, st.foot_contacts_left, st.foot_contacts_right
        )
        q_cmd, dq_cmd, kp, kd, t_ff = ctrl.step(st.q, st.dq, st.imu_gyro, est_state, tgt)
        hal.write_commands(ActuatorCommand(q_des=q_cmd, dq_des=dq_cmd, kp=kp, kd=kd, t_ff=t_ff))
        assert not hal.read_sensors().estopped


def test_hal_swap_and_ros2_bridge() -> None:
    mj_hal = MuJoCoHAL()
    mock_hal = MockCANBusHAL()
    _run_controller_on_hal(mj_hal, steps=100)
    _run_controller_on_hal(mock_hal, steps=100)
    assert len(mock_hal.last_tx_frames) == mock_hal.nu
    assert len(mock_hal.last_rx_frames) == mock_hal.nu

    kin = HumanoidKinematics()
    bridge = ROS2Bridge(kin.joint_names)
    st = mj_hal.read_sensors()
    js_msg = bridge.to_joint_state_msg(st)
    imu_msg = bridge.to_imu_msg(st)
    assert len(js_msg["position"]) == kin.nu
    assert "angular_velocity" in imu_msg
    parsed = bridge.from_actuator_cmd_msg({"q_des": st.q.tolist(), "kp": [100.0] * kin.nu, "kd": [5.0] * kin.nu})
    assert parsed.q_des.shape == (kin.nu,)
