"""Hardware Abstraction Layer contract with MuJoCoHAL and MockCANBusHAL implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from description.generator import DEFAULT_SPEC_PATH, load_spec
from hal.can_protocol import (
    decode_mit_command,
    decode_mit_state,
    encode_mit_command,
    encode_mit_state,
)
from hal.safety import SafetyConfig, SafetySupervisor
from sim.engine import MuJoCoEngine


@dataclass
class HardwareState:
    """Unified hardware/simulation sensor state."""

    timestamp_s: float
    q: np.ndarray
    dq: np.ndarray
    tau_measured: np.ndarray
    imu_gyro: np.ndarray
    imu_acc: np.ndarray
    pelvis_rpy: np.ndarray
    pelvis_z: float
    foot_contacts_left: np.ndarray
    foot_contacts_right: np.ndarray
    motor_temps_c: np.ndarray
    estopped: bool
    watchdog_tripped: bool


@dataclass
class ActuatorCommand:
    """MIT-style actuator command vector for all 23 active joints."""

    q_des: np.ndarray
    dq_des: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    t_ff: np.ndarray


class RobotHAL(ABC):
    """Hardware-agnostic interface identical across simulation and real CAN-FD hardware."""

    @abstractmethod
    def read_sensors(self) -> HardwareState:
        """Read latest joint, IMU, foot contact, and thermal telemetry."""

    @abstractmethod
    def write_commands(self, cmd: ActuatorCommand, refresh_heartbeat: bool = True) -> None:
        """Filter through SafetySupervisor and dispatch commands to actuators."""

    @abstractmethod
    def estop(self, reason: str = "manual") -> None:
        """Latch emergency stop and enter zero-torque damping mode."""

    @abstractmethod
    def reset_estop(self) -> None:
        """Explicitly clear E-stop latch after operator verification."""


class MuJoCoHAL(RobotHAL):
    """MuJoCo physics implementation of RobotHAL guarded by SafetySupervisor."""

    def __init__(
        self,
        engine: MuJoCoEngine | None = None,
        safety_cfg: SafetyConfig | None = None,
    ) -> None:
        self.engine = engine or MuJoCoEngine()
        self.safety = SafetySupervisor(cfg=safety_cfg)
        self._last_obs = self.engine.reset()
        self._sim_clock_s = float(self._last_obs.time_s)
        self.safety.heartbeat(self._sim_clock_s)

    def read_sensors(self) -> HardwareState:
        obs = self._last_obs
        return HardwareState(
            timestamp_s=obs.time_s,
            q=obs.q.copy(),
            dq=obs.dq.copy(),
            tau_measured=obs.tau_applied.copy(),
            imu_gyro=obs.imu_gyro.copy(),
            imu_acc=obs.imu_acc.copy(),
            pelvis_rpy=obs.pelvis_rpy.copy(),
            pelvis_z=float(obs.pelvis_pos[2]),
            foot_contacts_left=obs.left_foot_contacts.copy(),
            foot_contacts_right=obs.right_foot_contacts.copy(),
            motor_temps_c=self.safety.temps_c.copy(),
            estopped=self.safety.estopped,
            watchdog_tripped=self.safety.watchdog_tripped,
        )

    def write_commands(self, cmd: ActuatorCommand, refresh_heartbeat: bool = True) -> None:
        obs = self._last_obs
        self.safety.update_thermal_model(obs.tau_applied, self.engine.dt)
        q_s, dq_s, kp_s, kd_s, t_s = self.safety.filter_command(
            cmd.q_des,
            cmd.dq_des,
            cmd.kp,
            cmd.kd,
            cmd.t_ff,
            obs.q,
            obs.dq,
            obs.pelvis_rpy,
            float(obs.pelvis_pos[2]),
            now_s=obs.time_s,
            refresh_heartbeat=refresh_heartbeat,
        )
        self._last_obs = self.engine.step_pd(q_s, dq_s, kp_s, kd_s, t_s)

    def estop(self, reason: str = "manual") -> None:
        self.safety.trigger_estop(reason)

    def reset_estop(self) -> None:
        self.safety.reset_estop()
        self.safety.heartbeat(self._last_obs.time_s)


class MockCANBusHAL(RobotHAL):
    """Software-in-the-loop CAN-FD mock implementing the identical RobotHAL contract."""

    def __init__(
        self,
        spec_path: Path = DEFAULT_SPEC_PATH,
        safety_cfg: SafetyConfig | None = None,
        dt: float = 0.002,
    ) -> None:
        self.spec = load_spec(spec_path)
        self.dt = dt
        self.can_ids = [int(j["can_id"]) for j in self.spec["joints"]]
        self.nu = len(self.can_ids)
        self.safety = SafetySupervisor(spec_path=spec_path, cfg=safety_cfg)

        self.q = np.array([j["default_q"] for j in self.spec["joints"]], dtype=np.float64)
        self.dq = np.zeros(self.nu, dtype=np.float64)
        self.tau = np.zeros(self.nu, dtype=np.float64)
        self.pelvis_rpy = np.zeros(3, dtype=np.float64)
        self.pelvis_z = 0.7438
        self.time_s = 0.0
        self.last_tx_frames = []
        self.last_rx_frames = []
        self.safety.heartbeat(self.time_s)

    def read_sensors(self) -> HardwareState:
        self.last_rx_frames = [
            encode_mit_state(self.can_ids[i], float(self.q[i]), float(self.dq[i]), float(self.tau[i]), float(self.safety.temps_c[i]))
            for i in range(self.nu)
        ]
        q_rx = np.zeros(self.nu, dtype=np.float64)
        dq_rx = np.zeros(self.nu, dtype=np.float64)
        tau_rx = np.zeros(self.nu, dtype=np.float64)
        temps_rx = np.zeros(self.nu, dtype=np.float64)
        for i, fr in enumerate(self.last_rx_frames):
            _, p, v, t, tc = decode_mit_state(fr)
            q_rx[i], dq_rx[i], tau_rx[i], temps_rx[i] = p, v, t, tc

        return HardwareState(
            timestamp_s=self.time_s,
            q=q_rx,
            dq=dq_rx,
            tau_measured=tau_rx,
            imu_gyro=np.zeros(3, dtype=np.float64),
            imu_acc=np.array([0.0, 0.0, 9.81], dtype=np.float64),
            pelvis_rpy=self.pelvis_rpy.copy(),
            pelvis_z=self.pelvis_z,
            foot_contacts_left=np.full(4, 38.0, dtype=np.float64),
            foot_contacts_right=np.full(4, 38.0, dtype=np.float64),
            motor_temps_c=temps_rx,
            estopped=self.safety.estopped,
            watchdog_tripped=self.safety.watchdog_tripped,
        )

    def write_commands(self, cmd: ActuatorCommand, refresh_heartbeat: bool = True) -> None:
        q_s, dq_s, kp_s, kd_s, t_s = self.safety.filter_command(
            cmd.q_des,
            cmd.dq_des,
            cmd.kp,
            cmd.kd,
            cmd.t_ff,
            self.q,
            self.dq,
            self.pelvis_rpy,
            self.pelvis_z,
            now_s=self.time_s,
            refresh_heartbeat=refresh_heartbeat,
        )
        self.last_tx_frames = [
            encode_mit_command(self.can_ids[i], float(q_s[i]), float(dq_s[i]), float(kp_s[i]), float(kd_s[i]), float(t_s[i]))
            for i in range(self.nu)
        ]
        # Simple mock actuator step using decoded CAN frames
        for i, fr in enumerate(self.last_tx_frames):
            p_d, v_d, kp_d, kd_d, t_d = decode_mit_command(fr)
            tau_i = kp_d * (p_d - self.q[i]) + kd_d * (v_d - self.dq[i]) + t_d
            tau_i = float(np.clip(tau_i, -self.safety.peak_torque[i], self.safety.peak_torque[i]))
            self.tau[i] = tau_i
            self.dq[i] = 0.85 * self.dq[i] + 0.015 * tau_i
            self.q[i] = float(np.clip(self.q[i] + self.dq[i] * self.dt, self.safety.q_min[i], self.safety.q_max[i]))
        self.safety.update_thermal_model(self.tau, self.dt)
        self.time_s += self.dt

    def estop(self, reason: str = "manual") -> None:
        self.safety.trigger_estop(reason)

    def reset_estop(self) -> None:
        self.safety.reset_estop()
        self.safety.heartbeat(self.time_s)
