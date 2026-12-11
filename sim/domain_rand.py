"""Domain randomization hooks for sim-to-real robustness."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

SIM2REAL_STRESS_FRICTION_RANGE: tuple[float, float] = (0.65, 1.30)


@dataclass
class DomainRandConfig:
    """Bounds for physical and sensor domain randomization."""

    enabled: bool = False
    friction_range: tuple[float, float] = (0.7, 1.2)
    mass_scale_range: tuple[float, float] = (0.90, 1.10)
    motor_strength_range: tuple[float, float] = (0.88, 1.12)
    gyro_noise_std: float = 0.008
    acc_noise_std: float = 0.06
    encoder_pos_noise_std: float = 0.001
    encoder_vel_noise_std: float = 0.01
    delay_steps_range: tuple[int, int] = (0, 2)


class DomainRandomizer:
    """Applies deterministic per-episode randomization to a MuJoCo model."""

    def __init__(self, cfg: DomainRandConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or DomainRandConfig()
        self.rng = np.random.default_rng(seed)
        self.motor_scale = np.ones(1, dtype=np.float64)
        self.delay_steps = 0
        self._base_masses: np.ndarray | None = None
        self._base_frictions: np.ndarray | None = None

    def seed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def apply_to_model(self, model: mujoco.MjModel) -> None:
        if self._base_masses is None:
            self._base_masses = model.body_mass.copy()
        if self._base_frictions is None:
            self._base_frictions = model.geom_friction.copy()

        if not self.cfg.enabled:
            model.body_mass[:] = self._base_masses
            model.geom_friction[:] = self._base_frictions
            self.motor_scale = np.ones(model.nu, dtype=np.float64)
            self.delay_steps = 0
            return

        lo_m, hi_m = self.cfg.mass_scale_range
        scales = self.rng.uniform(lo_m, hi_m, size=model.nbody)
        scales[0] = 1.0  # world body
        model.body_mass[:] = self._base_masses * scales

        lo_f, hi_f = self.cfg.friction_range
        fric_scale = float(self.rng.uniform(lo_f, hi_f))
        model.geom_friction[:, 0] = self._base_frictions[:, 0] * fric_scale

        lo_s, hi_s = self.cfg.motor_strength_range
        self.motor_scale = self.rng.uniform(lo_s, hi_s, size=model.nu)

        lo_d, hi_d = self.cfg.delay_steps_range
        self.delay_steps = int(self.rng.integers(lo_d, hi_d + 1))

    def add_sensor_noise(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        acc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.cfg.enabled:
            return q, dq, gyro, acc
        q_n = q + self.rng.normal(0.0, self.cfg.encoder_pos_noise_std, size=q.shape)
        dq_n = dq + self.rng.normal(0.0, self.cfg.encoder_vel_noise_std, size=dq.shape)
        gyro_n = gyro + self.rng.normal(0.0, self.cfg.gyro_noise_std, size=gyro.shape)
        acc_n = acc + self.rng.normal(0.0, self.cfg.acc_noise_std, size=acc.shape)
        return q_n, dq_n, gyro_n, acc_n


def sim2real_stress_randomizer(
    seed: int = 0,
    friction_range: tuple[float, float] = SIM2REAL_STRESS_FRICTION_RANGE,
) -> DomainRandomizer:
    """Domain randomizer for sim2real stress checks.

    Scales every geom's sliding friction by a factor drawn per episode from
    ``friction_range`` (default 0.65-1.30) while keeping mass, motor strength
    and actuation delay nominal, so a chore's friction sensitivity can be
    isolated.  Pass ``friction_range=(s, s)`` for a deterministic endpoint.
    """
    cfg = DomainRandConfig(
        enabled=True,
        friction_range=friction_range,
        mass_scale_range=(1.0, 1.0),
        motor_strength_range=(1.0, 1.0),
        delay_steps_range=(0, 0),
    )
    return DomainRandomizer(cfg, seed=seed)
