"""Linux SocketCAN MIT CAN-FD hardware interface (with deterministic mock transport)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from description.generator import DEFAULT_SPEC_PATH, load_spec
from hal.can_protocol import (
    CANFDFrame,
    decode_mit_state,
    encode_mit_command,
    encode_mit_state,
)
from hal.interface import ActuatorCommand, HardwareState, RobotHAL
from hal.safety import SafetyConfig, SafetySupervisor


class CANBusTransport(Protocol):
    """Minimal frame send/recv contract satisfied by python-can Bus or offline mock bus."""

    def send(self, frame: CANFDFrame) -> None: ...

    def recv(self, timeout_s: float = 0.001) -> CANFDFrame | None: ...

    def shutdown(self) -> None: ...


@dataclass
class LoopbackCANTransport:
    """In-memory deterministic loopback CAN-FD transport for offline HAL & CI verification."""

    can_ids: list[int]
    default_q: np.ndarray

    def __post_init__(self) -> None:
        self._rx_queue: list[CANFDFrame] = []
        self._q = self.default_q.copy()
        self._dq = np.zeros_like(self.default_q)
        self._tau = np.zeros_like(self.default_q)
        self._temp = np.full(len(self.can_ids), 28.0, dtype=np.float64)
        self._id_to_idx = {cid: i for i, cid in enumerate(self.can_ids)}
        self.tx_count = 0

    def send(self, frame: CANFDFrame) -> None:
        self.tx_count += 1
        idx = self._id_to_idx.get(frame.can_id)
        if idx is None:
            return
        from hal.can_protocol import decode_mit_command

        p, v, kp, kd, t_ff = decode_mit_command(frame)
        # First-order compliant response + state feedback frame
        tau = kp * (p - self._q[idx]) + kd * (v - self._dq[idx]) + t_ff
        self._q[idx] = 0.9 * self._q[idx] + 0.1 * p
        self._dq[idx] = 0.8 * self._dq[idx] + 0.2 * v
        self._tau[idx] = tau
        self._rx_queue.append(
            encode_mit_state(
                frame.can_id,
                float(self._q[idx]),
                float(self._dq[idx]),
                float(self._tau[idx]),
                float(self._temp[idx]),
            )
        )

    def recv(self, timeout_s: float = 0.001) -> CANFDFrame | None:
        _ = timeout_s
        if self._rx_queue:
            return self._rx_queue.pop(0)
        return None

    def shutdown(self) -> None:
        self._rx_queue.clear()


class PythonCANTransport:
    """Wraps python-can SocketCAN Bus for real QDD actuators (Damiao / MyActuator / RobStride / ODrive)."""

    def __init__(self, channel: str = "can0", bitrate: int = 1_000_000, data_bitrate: int = 5_000_000) -> None:
        try:
            import can  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Real SocketCAN hardware requires 'python-can' (`pip install python-can`)."
            ) from exc
        self._can = can
        self._bus = can.interface.Bus(
            channel=channel,
            interface="socketcan",
            bitrate=bitrate,
            data_bitrate=data_bitrate,
            fd=True,
        )

    def send(self, frame: CANFDFrame) -> None:
        msg = self._can.Message(
            arbitration_id=frame.can_id,
            data=frame.data,
            is_extended_id=False,
            is_fd=frame.is_fd,
        )
        self._bus.send(msg)

    def recv(self, timeout_s: float = 0.001) -> CANFDFrame | None:
        msg = self._bus.recv(timeout=timeout_s)
        if msg is None:
            return None
        return CANFDFrame(can_id=int(msg.arbitration_id), data=bytes(msg.data), is_fd=bool(msg.is_fd))

    def shutdown(self) -> None:
        self._bus.shutdown()


class LinuxSocketCANHAL(RobotHAL):
    """Real-time CAN-FD RobotHAL implementation guarded by non-bypassable SafetySupervisor."""

    def __init__(
        self,
        channel: str = "can0",
        transport: CANBusTransport | None = None,
        safety_cfg: SafetyConfig | None = None,
        dry_run: bool = False,
    ) -> None:
        self.spec = load_spec(DEFAULT_SPEC_PATH)
        self.nu = len(self.spec["joints"])
        self.can_ids = [int(j["can_id"]) for j in self.spec["joints"]]
        self._id_to_idx = {cid: i for i, cid in enumerate(self.can_ids)}
        self.default_q = np.array([j["default_q"] for j in self.spec["joints"]], dtype=np.float64)

        if transport is not None:
            self.transport: CANBusTransport = transport
        elif dry_run:
            self.transport = LoopbackCANTransport(self.can_ids, self.default_q)
        else:
            self.transport = PythonCANTransport(channel=channel)

        self.safety = SafetySupervisor(cfg=safety_cfg)
        self._t0 = time.monotonic()
        self._q = self.default_q.copy()
        self._dq = np.zeros(self.nu, dtype=np.float64)
        self._tau = np.zeros(self.nu, dtype=np.float64)
        self._rpy = np.zeros(3, dtype=np.float64)
        self._pelvis_z = float(self.spec["robot"]["nominal_standing_pelvis_z_m"])
        self.safety.heartbeat(0.0)

    def _poll_feedback(self, max_frames: int = 64) -> None:
        for _ in range(max_frames):
            frame = self.transport.recv(timeout_s=0.0)
            if frame is None:
                break
            cid, pos, vel, torq, temp = decode_mit_state(frame)
            idx = self._id_to_idx.get(cid)
            if idx is not None:
                self._q[idx] = pos
                self._dq[idx] = vel
                self._tau[idx] = torq
                self.safety.temps_c[idx] = temp

    def read_sensors(self) -> HardwareState:
        self._poll_feedback()
        now = time.monotonic() - self._t0
        return HardwareState(
            timestamp_s=now,
            q=self._q.copy(),
            dq=self._dq.copy(),
            tau_measured=self._tau.copy(),
            imu_gyro=np.zeros(3, dtype=np.float64),
            imu_acc=np.array([0.0, 0.0, 9.81], dtype=np.float64),
            pelvis_rpy=self._rpy.copy(),
            pelvis_z=self._pelvis_z,
            foot_contacts_left=np.full(4, 38.0, dtype=np.float64),
            foot_contacts_right=np.full(4, 38.0, dtype=np.float64),
            motor_temps_c=self.safety.temps_c.copy(),
            estopped=self.safety.estopped,
            watchdog_tripped=self.safety.watchdog_tripped,
        )

    def write_commands(self, cmd: ActuatorCommand, refresh_heartbeat: bool = True) -> None:
        now = time.monotonic() - self._t0
        q_s, dq_s, kp_s, kd_s, t_s = self.safety.filter_command(
            cmd.q_des,
            cmd.dq_des,
            cmd.kp,
            cmd.kd,
            cmd.t_ff,
            self._q,
            self._dq,
            self._rpy,
            self._pelvis_z,
            now_s=now,
            refresh_heartbeat=refresh_heartbeat,
        )
        for i, cid in enumerate(self.can_ids):
            frame = encode_mit_command(
                cid,
                float(q_s[i]),
                float(dq_s[i]),
                float(kp_s[i]),
                float(kd_s[i]),
                float(t_s[i]),
            )
            self.transport.send(frame)
        self._poll_feedback()

    def estop(self, reason: str = "manual") -> None:
        self.safety.trigger_estop(reason)
        zero = np.zeros(self.nu, dtype=np.float64)
        kd_safe = np.full(self.nu, self.safety.cfg.safe_damping_kd, dtype=np.float64)
        for i, cid in enumerate(self.can_ids):
            self.transport.send(encode_mit_command(cid, float(self._q[i]), 0.0, 0.0, float(kd_safe[i]), float(zero[i])))

    def reset_estop(self) -> None:
        self.safety.reset_estop()
        self.safety.heartbeat(time.monotonic() - self._t0)

    def close(self) -> None:
        self.transport.shutdown()
