"""Non-bypassable Safety Supervisor sitting between all controllers and actuators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from description.generator import DEFAULT_SPEC_PATH, load_spec


@dataclass
class SafetyConfig:
    """Safety envelope and thermal derating thresholds."""

    heartbeat_timeout_s: float = 0.020
    safe_damping_kd: float = 4.0
    soft_limit_margin_rad: float = 0.02
    max_tilt_rad: float = math.radians(45.0)
    min_pelvis_z_m: float = 0.35
    ambient_temp_c: float = 25.0
    thermal_derate_start_c: float = 85.0
    thermal_cutoff_c: float = 115.0


class SafetySupervisor:
    """Enforces joint limits, thermal torque derating, watchdog damping, and E-stop latching."""

    def __init__(self, spec_path: Path = DEFAULT_SPEC_PATH, cfg: SafetyConfig | None = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self.spec = load_spec(spec_path)
        self.nu = len(self.spec["joints"])
        families = self.spec["actuator_families"]

        self.q_min = np.array([j["range_rad"][0] for j in self.spec["joints"]], dtype=np.float64)
        self.q_max = np.array([j["range_rad"][1] for j in self.spec["joints"]], dtype=np.float64)
        self.vel_max = np.array([families[j["family"]]["max_vel_rad_s"] for j in self.spec["joints"]], dtype=np.float64)
        self.peak_torque = np.array([families[j["family"]]["peak_torque_nm"] for j in self.spec["joints"]], dtype=np.float64)
        self.cont_torque = np.array([families[j["family"]]["continuous_torque_nm"] for j in self.spec["joints"]], dtype=np.float64)
        self.winding_r = np.array([families[j["family"]]["winding_resistance_ohm"] for j in self.spec["joints"]], dtype=np.float64)
        self.gear_ratio = np.array([families[j["family"]]["gear_ratio"] for j in self.spec["joints"]], dtype=np.float64)
        self.r_th = np.array([families[j["family"]]["thermal_resistance_c_w"] for j in self.spec["joints"]], dtype=np.float64)

        self.temps_c = np.full(self.nu, self.cfg.ambient_temp_c, dtype=np.float64)
        self.estopped = False
        self.estop_reason = ""
        self.watchdog_tripped = False
        self._last_heartbeat_s: float | None = None

    def trigger_estop(self, reason: str) -> None:
        self.estopped = True
        if not self.estop_reason:
            self.estop_reason = reason

    def reset_estop(self) -> None:
        self.estopped = False
        self.estop_reason = ""
        self.watchdog_tripped = False
        self._last_heartbeat_s = None

    def heartbeat(self, now_s: float) -> None:
        self._last_heartbeat_s = float(now_s)
        self.watchdog_tripped = False

    def update_thermal_model(self, tau_measured: np.ndarray, dt_s: float) -> np.ndarray:
        """First-order lumped thermal RC model per actuator."""
        c_th = 45.0  # J/C thermal capacitance
        i_phase = np.abs(tau_measured) / (self.gear_ratio * 0.11)
        p_loss = 0.5 * (i_phase ** 2) * self.winding_r
        d_temp = (p_loss - (self.temps_c - self.cfg.ambient_temp_c) / self.r_th) / c_th
        self.temps_c = np.clip(self.temps_c + d_temp * dt_s, self.cfg.ambient_temp_c, 160.0)
        return self.temps_c.copy()

    def effective_torque_limits(self) -> np.ndarray:
        """Compute thermally derated torque limits per joint."""
        limits = self.peak_torque.copy()
        for i in range(self.nu):
            t = float(self.temps_c[i])
            if t >= self.cfg.thermal_cutoff_c:
                limits[i] = 0.0
            elif t > self.cfg.thermal_derate_start_c:
                frac = (t - self.cfg.thermal_derate_start_c) / (
                    self.cfg.thermal_cutoff_c - self.cfg.thermal_derate_start_c
                )
                limits[i] = self.peak_torque[i] * (1.0 - frac) + self.cont_torque[i] * frac * 0.5
        return np.maximum(0.0, limits)

    def check_state_invariants(self, pelvis_rpy: np.ndarray, pelvis_z: float) -> None:
        if (
            np.any(~np.isfinite(pelvis_rpy))
            or not np.isfinite(pelvis_z)
            or abs(float(pelvis_rpy[0])) > self.cfg.max_tilt_rad
            or abs(float(pelvis_rpy[1])) > self.cfg.max_tilt_rad
            or pelvis_z < self.cfg.min_pelvis_z_m
        ):
            self.trigger_estop(
                f"Fall/tilt invariant tripped (roll={math.degrees(pelvis_rpy[0]):.1f}deg, "
                f"pitch={math.degrees(pelvis_rpy[1]):.1f}deg, z={pelvis_z:.2f}m)"
            )

    def filter_command(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        t_ff: np.ndarray,
        q_meas: np.ndarray,
        dq_meas: np.ndarray,
        pelvis_rpy: np.ndarray,
        pelvis_z: float,
        now_s: float,
        refresh_heartbeat: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Validate, clamp, and derate commands; enforce watchdog and E-stop latch."""
        if refresh_heartbeat:
            self.heartbeat(now_s)

        for arr in (q_des, dq_des, kp, kd, t_ff, q_meas, dq_meas):
            if np.any(~np.isfinite(arr)):
                self.trigger_estop("Non-finite control or sensor vector detected")
                break

        self.check_state_invariants(pelvis_rpy, pelvis_z)

        if self._last_heartbeat_s is not None and (now_s - self._last_heartbeat_s) > self.cfg.heartbeat_timeout_s:
            self.watchdog_tripped = True

        if self.estopped or self.watchdog_tripped:
            return (
                q_meas.copy(),
                np.zeros(self.nu, dtype=np.float64),
                np.zeros(self.nu, dtype=np.float64),
                np.full(self.nu, self.cfg.safe_damping_kd, dtype=np.float64),
                np.zeros(self.nu, dtype=np.float64),
            )

        soft_margin = np.minimum(self.cfg.soft_limit_margin_rad, 0.05 * (self.q_max - self.q_min))
        q_lo = self.q_min + soft_margin
        q_hi = self.q_max - soft_margin
        q_safe = np.clip(q_des, q_lo, q_hi)
        dq_safe = np.clip(dq_des, -self.vel_max, self.vel_max)
        kp_safe = np.clip(kp, 0.0, 500.0)
        kd_safe = np.clip(kd, 0.0, 50.0)

        limits = self.effective_torque_limits()
        # Clamp t_ff directly and reduce kp term if combined PD+FF would exceed limits
        t_ff_safe = np.clip(t_ff, -limits, limits)
        pd_pred = kp_safe * (q_safe - q_meas) + kd_safe * (dq_safe - dq_meas)
        total_pred = pd_pred + t_ff_safe
        excess = np.abs(total_pred) > limits
        if np.any(excess):
            clamped_total = np.clip(total_pred, -limits, limits)
            t_ff_safe = np.where(excess, clamped_total - pd_pred, t_ff_safe)
            t_ff_safe = np.clip(t_ff_safe, -limits, limits)

        return q_safe, dq_safe, kp_safe, kd_safe, t_ff_safe
