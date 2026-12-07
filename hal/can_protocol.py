"""Deterministic MIT-style CAN-FD motor packet encoder and decoder."""

from __future__ import annotations

from dataclasses import dataclass

# MIT Motor Control Protocol Ranges
P_MIN, P_MAX = -12.5, 12.5      # rad (16-bit)
V_MIN, V_MAX = -30.0, 30.0      # rad/s (12-bit)
KP_MIN, KP_MAX = 0.0, 500.0     # N*m/rad (12-bit)
KD_MIN, KD_MAX = 0.0, 50.0      # N*m*s/rad (12-bit)
T_MIN, T_MAX = -120.0, 120.0    # N*m (12-bit)


@dataclass(frozen=True)
class CANFDFrame:
    """Single CAN-FD motor command or feedback frame."""

    can_id: int
    data: bytes
    is_fd: bool = True


def _float_to_uint(x: float, x_min: float, x_max: float, bits: int) -> int:
    span = x_max - x_min
    clamped = max(x_min, min(x_max, float(x)))
    max_int = (1 << bits) - 1
    return int(round((clamped - x_min) * max_int / span))


def _uint_to_float(x_int: int, x_min: float, x_max: float, bits: int) -> float:
    span = x_max - x_min
    max_int = (1 << bits) - 1
    return float(x_int) * span / float(max_int) + x_min


def encode_mit_command(
    can_id: int,
    p_des: float,
    v_des: float,
    kp: float,
    kd: float,
    t_ff: float,
) -> CANFDFrame:
    """Pack MIT motor command (p_des, v_des, kp, kd, t_ff) into 8 bytes (64 bits)."""
    p_int = _float_to_uint(p_des, P_MIN, P_MAX, 16)
    v_int = _float_to_uint(v_des, V_MIN, V_MAX, 12)
    kp_int = _float_to_uint(kp, KP_MIN, KP_MAX, 12)
    kd_int = _float_to_uint(kd, KD_MIN, KD_MAX, 12)
    t_int = _float_to_uint(t_ff, T_MIN, T_MAX, 12)

    buf = bytes(
        [
            (p_int >> 8) & 0xFF,
            p_int & 0xFF,
            (v_int >> 4) & 0xFF,
            ((v_int & 0x0F) << 4) | ((kp_int >> 8) & 0x0F),
            kp_int & 0xFF,
            (kd_int >> 4) & 0xFF,
            ((kd_int & 0x0F) << 4) | ((t_int >> 8) & 0x0F),
            t_int & 0xFF,
        ]
    )
    return CANFDFrame(can_id=can_id, data=buf, is_fd=True)


def decode_mit_command(frame: CANFDFrame) -> tuple[float, float, float, float, float]:
    """Unpack 8-byte MIT motor command into (p_des, v_des, kp, kd, t_ff)."""
    b = frame.data
    if len(b) != 8:
        raise ValueError(f"Expected 8-byte MIT frame, got {len(b)}")
    p_int = (b[0] << 8) | b[1]
    v_int = (b[2] << 4) | (b[3] >> 4)
    kp_int = ((b[3] & 0x0F) << 8) | b[4]
    kd_int = (b[5] << 4) | (b[6] >> 4)
    t_int = ((b[6] & 0x0F) << 8) | b[7]
    return (
        _uint_to_float(p_int, P_MIN, P_MAX, 16),
        _uint_to_float(v_int, V_MIN, V_MAX, 12),
        _uint_to_float(kp_int, KP_MIN, KP_MAX, 12),
        _uint_to_float(kd_int, KD_MIN, KD_MAX, 12),
        _uint_to_float(t_int, T_MIN, T_MAX, 12),
    )


def encode_mit_state(can_id: int, pos: float, vel: float, torque: float, temp_c: float = 35.0) -> CANFDFrame:
    """Pack MIT motor telemetry feedback into 8 bytes."""
    p_int = _float_to_uint(pos, P_MIN, P_MAX, 16)
    v_int = _float_to_uint(vel, V_MIN, V_MAX, 12)
    t_int = _float_to_uint(torque, T_MIN, T_MAX, 12)
    temp_byte = max(0, min(255, int(round(temp_c + 40.0))))
    buf = bytes(
        [
            can_id & 0xFF,
            (p_int >> 8) & 0xFF,
            p_int & 0xFF,
            (v_int >> 4) & 0xFF,
            ((v_int & 0x0F) << 4) | ((t_int >> 8) & 0x0F),
            t_int & 0xFF,
            temp_byte,
            0x00,
        ]
    )
    return CANFDFrame(can_id=can_id, data=buf, is_fd=True)


def decode_mit_state(frame: CANFDFrame) -> tuple[int, float, float, float, float]:
    """Unpack 8-byte MIT telemetry into (can_id, pos, vel, torque, temp_c)."""
    b = frame.data
    if len(b) != 8:
        raise ValueError(f"Expected 8-byte MIT state frame, got {len(b)}")
    cid = b[0]
    p_int = (b[1] << 8) | b[2]
    v_int = (b[3] << 4) | (b[4] >> 4)
    t_int = ((b[4] & 0x0F) << 8) | b[5]
    temp_c = float(b[6]) - 40.0
    return (
        cid,
        _uint_to_float(p_int, P_MIN, P_MAX, 16),
        _uint_to_float(v_int, V_MIN, V_MAX, 12),
        _uint_to_float(t_int, T_MIN, T_MAX, 12),
        temp_c,
    )
