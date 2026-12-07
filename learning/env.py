"""Gymnasium-style MuJoCo RL locomotion environment for OpenBiped."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from control.balance_controller import WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine, SimObservation


@dataclass
class EnvConfig:
    """Configuration for the 50 Hz RL locomotion environment."""

    episode_duration_s: float = 10.0
    action_scale_rad: float = 0.25
    vx_cmd_range: tuple[float, float] = (0.0, 0.5)
    vy_cmd_range: tuple[float, float] = (-0.15, 0.15)
    wz_cmd_range: tuple[float, float] = (-0.3, 0.3)
    use_gravity_feedforward: bool = True
    domain_rand: bool = False


class HumanoidLocomotionEnv:
    """50 Hz RL environment wrapping the 500 Hz MuJoCoEngine."""

    def __init__(self, cfg: EnvConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)
        dr = DomainRandomizer(DomainRandConfig(enabled=self.cfg.domain_rand), seed=seed)
        self.engine = MuJoCoEngine(domain_randomizer=dr)
        self.kin = HumanoidKinematics()
        self.balance = WholeBodyBalanceController(self.kin)

        self.nu = self.engine.nu
        self.action_dim = self.nu
        self.obs_dim = 2 + 3 + 3 + 3 + 3 * self.nu  # 80
        self.max_steps = int(round(self.cfg.episode_duration_s / (self.engine.dt * self.engine.decimation)))

        self.cmd = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.step_count = 0
        self.nominal_z = 0.7438
        self._last_obs: SimObservation | None = None

    def _build_obs(self, sim_obs: SimObservation) -> np.ndarray:
        # Project world gravity [0, 0, -1] into pelvis frame using roll/pitch
        roll, pitch = float(sim_obs.pelvis_rpy[0]), float(sim_obs.pelvis_rpy[1])
        proj_g = np.array(
            [
                np.sin(pitch),
                -np.sin(roll) * np.cos(pitch),
                -np.cos(roll) * np.cos(pitch),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                sim_obs.pelvis_rpy[:2],
                sim_obs.imu_gyro * 0.25,
                proj_g,
                self.cmd,
                sim_obs.q - self.engine.default_q,
                sim_obs.dq * 0.1,
                self.prev_action,
            ]
        ).astype(np.float32)

    def reset(self, seed: int | None = None, cmd: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.engine.domain_rand.seed(seed)
        sim_obs = self.engine.reset(keyframe="stand")
        self.nominal_z = float(sim_obs.pelvis_pos[2])
        self.step_count = 0
        self.prev_action.fill(0.0)
        if cmd is not None:
            self.cmd = np.asarray(cmd, dtype=np.float64).copy()
        else:
            self.cmd = np.array(
                [
                    self.rng.uniform(*self.cfg.vx_cmd_range),
                    self.rng.uniform(*self.cfg.vy_cmd_range),
                    self.rng.uniform(*self.cfg.wz_cmd_range),
                ],
                dtype=np.float64,
            )
        self._last_obs = sim_obs
        return self._build_obs(sim_obs), {"time_s": sim_obs.time_s, "cmd": self.cmd.copy()}

    def _compute_reward(self, sim_obs: SimObservation, action: np.ndarray) -> tuple[float, dict[str, float]]:
        vx, vy = float(sim_obs.pelvis_linvel[0]), float(sim_obs.pelvis_linvel[1])
        wz = float(sim_obs.imu_gyro[2])
        vel_err = (vx - self.cmd[0]) ** 2 + (vy - self.cmd[1]) ** 2 + 0.5 * (wz - self.cmd[2]) ** 2
        r_vel = 1.5 * float(np.exp(-2.5 * vel_err))

        roll, pitch = float(sim_obs.pelvis_rpy[0]), float(sim_obs.pelvis_rpy[1])
        r_upright = -2.0 * (roll ** 2 + pitch ** 2)
        r_height = -4.0 * ((float(sim_obs.pelvis_pos[2]) - self.nominal_z) ** 2)
        r_torque = -1e-4 * float(np.sum(sim_obs.tau_applied ** 2))
        r_action_rate = -0.02 * float(np.sum((action - self.prev_action) ** 2))

        l_contact = float(sim_obs.left_grf_z > 20.0)
        r_contact = float(sim_obs.right_grf_z > 20.0)
        r_contact_bal = 0.25 if (l_contact + r_contact) >= 1.0 else -0.2
        r_alive = 0.5

        total = r_vel + r_upright + r_height + r_torque + r_action_rate + r_contact_bal + r_alive
        return total, {
            "r_vel": r_vel,
            "r_upright": r_upright,
            "r_height": r_height,
            "r_torque": r_torque,
            "r_action_rate": r_action_rate,
            "r_alive": r_alive,
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q_des = np.clip(
            self.engine.default_q + self.cfg.action_scale_rad * act,
            self.engine.q_min,
            self.engine.q_max,
        )

        sim_obs = self._last_obs
        for _ in range(self.engine.decimation):
            t_ff = (
                self.balance.compute_gravity_feedforward(self.engine.data.qpos[7 : 7 + self.nu], 0.5, 0.5)
                if self.cfg.use_gravity_feedforward
                else None
            )
            sim_obs = self.engine.step_pd(q_des, t_ff=t_ff)

        assert sim_obs is not None
        self._last_obs = sim_obs
        self.step_count += 1

        reward, terms = self._compute_reward(sim_obs, act)
        self.prev_action = act.copy()

        bad_nan = bool(np.any(np.isnan(sim_obs.q)) or np.any(np.isnan(sim_obs.pelvis_pos)))
        fallen = bool(
            sim_obs.pelvis_pos[2] < 0.45
            or abs(sim_obs.pelvis_rpy[0]) > 0.8
            or abs(sim_obs.pelvis_rpy[1]) > 0.8
        )
        terminated = bad_nan or fallen
        truncated = self.step_count >= self.max_steps
        obs = self._build_obs(sim_obs)
        info = {
            "time_s": sim_obs.time_s,
            "pelvis_z": float(sim_obs.pelvis_pos[2]),
            "pelvis_rpy": sim_obs.pelvis_rpy.copy(),
            "reward_terms": terms,
        }
        return obs, float(reward), terminated, truncated, info
