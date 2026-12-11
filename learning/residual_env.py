"""14-DoF Lower-Body + Waist Residual RL Locomotion Environment (zero ground-truth leakage)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from control.gait_planner import LIPMGaitPlanner
from control.kinematics import HumanoidKinematics
from control.state_estimator import EstimatedState, FloatingBaseEstimator
from sim.disturbance import PushEvent
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine, SimObservation


@dataclass
class PushCurriculumConfig:
    """Bounds for the random torso push-recovery curriculum."""

    enabled: bool = True
    force_min_n: float = 10.0
    force_max_n: float = 25.0
    duration_s: float = 0.10
    first_push_after_s: float = 1.0
    min_interval_s: float = 1.5
    max_level: int = 5
    successes_per_level: int = 2
    body_name: str = "torso_link"

    def __post_init__(self) -> None:
        if self.force_min_n < 0.0 or self.force_max_n <= self.force_min_n:
            raise ValueError("push forces must satisfy 0 <= force_min_n < force_max_n")
        if self.duration_s <= 0.0 or self.first_push_after_s < 0.0 or self.min_interval_s <= 0.0:
            raise ValueError("push duration/interval must be positive and first push non-negative")
        if self.max_level < 0 or self.successes_per_level < 1:
            raise ValueError("push curriculum levels must be >= 0 with at least one success per level")


class PushCurriculum:
    """Stateful push scheduler whose difficulty adapts to episode outcomes."""

    def __init__(self, cfg: PushCurriculumConfig | None = None) -> None:
        self.cfg = cfg or PushCurriculumConfig()
        self.level = 0
        self._survival_streak = 0

    @property
    def curriculum_level(self) -> int:
        return self.level

    @curriculum_level.setter
    def curriculum_level(self, value: int) -> None:
        self.level = int(np.clip(value, 0, self.cfg.max_level))

    def _fraction(self, level: int | None) -> float:
        if self.cfg.max_level <= 0:
            return 1.0
        lvl = self.level if level is None else int(level)
        return float(np.clip(lvl, 0, self.cfg.max_level) / self.cfg.max_level)

    def force_range(self, level: int | None = None) -> tuple[float, float]:
        """Inclusive force bounds (N) at a curriculum level; always within cfg bounds."""
        span = self.cfg.force_max_n - self.cfg.force_min_n
        lo = self.cfg.force_min_n + 0.5 * span * self._fraction(level)
        hi = min(self.cfg.force_max_n, lo + 0.5 * span)
        return float(lo), float(max(hi, lo))

    def mean_interval_s(self, level: int | None = None) -> float:
        """Mean spacing between pushes; shrinks from 2.5 s toward min_interval_s."""
        frac = self._fraction(level)
        return float(max(self.cfg.min_interval_s, 2.5 * (1.0 - frac) + self.cfg.min_interval_s * frac))

    def schedule(
        self, rng: np.random.Generator, episode_duration_s: float, level: int | None = None
    ) -> list[PushEvent]:
        """Sample one episode of horizontal torso pushes ending before the episode does."""
        if not self.cfg.enabled:
            return []
        latest_start = float(episode_duration_s) - self.cfg.duration_s - 0.05
        if latest_start <= 0.0:
            return []
        mean_interval = self.mean_interval_s(level)
        first_lo = min(self.cfg.first_push_after_s, max(0.2, 0.5 * latest_start))
        first_hi = min(self.cfg.first_push_after_s + 0.5 * mean_interval, latest_start)
        t = float(rng.uniform(first_lo, max(first_hi, first_lo)))
        lo_f, hi_f = self.force_range(level)
        events: list[PushEvent] = []
        while t <= latest_start:
            magnitude = float(rng.uniform(lo_f, hi_f))
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            events.append(
                PushEvent(
                    start_s=float(t),
                    duration_s=float(self.cfg.duration_s),
                    force_xyz=(magnitude * float(np.cos(angle)), magnitude * float(np.sin(angle)), 0.0),
                    body_name=self.cfg.body_name,
                )
            )
            t += float(rng.uniform(0.8 * mean_interval, 1.2 * mean_interval))
        return events

    def record_outcome(self, survived: bool) -> int:
        """Adapt the level after an episode: up on sustained survival, down on a fall."""
        if not self.cfg.enabled:
            return self.level
        if survived:
            self._survival_streak += 1
            if self._survival_streak >= self.cfg.successes_per_level:
                self.level = min(self.cfg.max_level, self.level + 1)
                self._survival_streak = 0
        else:
            self.level = max(0, self.level - 1)
            self._survival_streak = 0
        return self.level

    def reset_state(self) -> None:
        self.level = 0
        self._survival_streak = 0


def _push_info(events: list[PushEvent]) -> list[dict[str, Any]]:
    return [
        {
            "start_s": float(ev.start_s),
            "duration_s": float(ev.duration_s),
            "force_xyz": [float(v) for v in ev.force_xyz],
            "force_n": float(np.linalg.norm(ev.force_xyz)),
            "body_name": ev.body_name,
        }
        for ev in events
    ]


@dataclass
class ResidualEnvConfig:
    """Configuration for 50 Hz 14-DoF Residual DCM Locomotion + push-recovery curriculum."""

    episode_duration_s: float = 6.0
    residual_scale_rad: float = 0.12
    vx_cmd_range: tuple[float, float] = (0.08, 0.24)
    vy_cmd_range: tuple[float, float] = (-0.05, 0.05)
    wz_cmd_range: tuple[float, float] = (-0.18, 0.18)
    domain_rand: bool = True
    push_curriculum: PushCurriculumConfig = field(default_factory=PushCurriculumConfig)


class ResidualLocomotionEnv:
    """50 Hz residual RL environment layered on Capture-Point DCM controller (leaves 18 upper-body DoFs free)."""

    def __init__(self, cfg: ResidualEnvConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or ResidualEnvConfig()
        self.residual_cfg = self.cfg
        self.rng = np.random.default_rng(seed)
        dr = DomainRandomizer(
            DomainRandConfig(
                enabled=self.cfg.domain_rand,
                friction_range=(0.70, 1.25),
                mass_scale_range=(0.90, 1.12),
                motor_strength_range=(0.90, 1.10),
                delay_steps_range=(0, 2),
            ),
            seed=seed,
        )
        self.engine = MuJoCoEngine(domain_randomizer=dr)
        self.kin = HumanoidKinematics()
        self.gait = LIPMGaitPlanner(self.kin)
        self.est = FloatingBaseEstimator(self.kin, dt=self.engine.dt)

        self.residual_joint_names = (
            [self.kin.joint_names[i] for i in self.kin.leg_indices["left"]]
            + [self.kin.joint_names[i] for i in self.kin.leg_indices["right"]]
            + ["waist_yaw", "waist_pitch"]
        )
        self.residual_idx = np.array([self.kin.jidx[n] for n in self.residual_joint_names], dtype=np.int64)
        self.residual_joint_indices = [int(i) for i in self.residual_idx]
        self.action_dim = len(self.residual_idx)  # 14
        self.nu = self.engine.nu
        # 2(est rpy) + 3(gyro) + 3(proj_g) + 2(phase) + 3(cmd) + 14(q_err) + 14(dq) + 14(prev_act) + 2(dcm) = 57
        self.obs_dim = 57
        self.max_steps = int(round(self.cfg.episode_duration_s / (self.engine.dt * self.engine.decimation)))

        self.cmd = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.step_count = 0
        self.nominal_z = 0.728
        self._last_obs: SimObservation | None = None
        self._last_est: EstimatedState | None = None
        self._last_q_dcm = self.kin.default_q.copy()
        self.push_curriculum = PushCurriculum(self.cfg.push_curriculum)
        self.curriculum = self.push_curriculum
        self.scheduled_pushes: list[PushEvent] = []
        self.last_baseline_q_des: np.ndarray | None = None
        self.last_q_cmd: np.ndarray | None = None
        self._episode_outcome_recorded = False

    @property
    def push_level(self) -> int:
        return self.push_curriculum.level

    @property
    def curriculum_level(self) -> int:
        return self.push_curriculum.level

    def current_push_force_range(self) -> tuple[float, float]:
        return self.push_curriculum.force_range()

    def build_obs(
        self,
        sim_obs: SimObservation,
        est: EstimatedState,
        q_dcm: np.ndarray,
        cmd: np.ndarray,
        prev_action: np.ndarray,
        dcm_xy: np.ndarray,
    ) -> np.ndarray:
        """Construct 57-D zero-oracle observation purely from IMU, encoders, and FloatingBaseEstimator."""
        roll, pitch = float(est.rpy[0]), float(est.rpy[1])
        proj_g = np.array(
            [
                np.sin(pitch),
                -np.sin(roll) * np.cos(pitch),
                -np.cos(roll) * np.cos(pitch),
            ],
            dtype=np.float64,
        )
        phase = ((max(0.0, sim_obs.time_s - 0.45)) % self.gait.cfg.step_period_s) / self.gait.cfg.step_period_s
        clock = np.array([np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase)], dtype=np.float64)
        q_err = sim_obs.q[self.residual_idx] - q_dcm[self.residual_idx]
        dq_res = sim_obs.dq[self.residual_idx] * 0.1
        return np.concatenate(
            [
                est.rpy[:2],
                sim_obs.imu_gyro * 0.25,
                proj_g,
                clock,
                cmd,
                q_err,
                dq_res,
                prev_action,
                dcm_xy * 10.0,
            ]
        ).astype(np.float32)

    def reset(
        self,
        seed: int | None = None,
        cmd: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.engine.domain_rand.seed(seed)
        sim_obs = self.engine.reset(keyframe="stand")
        self.est.reset(init_z=float(sim_obs.pelvis_pos[2]), init_rpy=sim_obs.pelvis_rpy)
        self.gait.reset()
        st = self.est.update(
            sim_obs.imu_gyro,
            sim_obs.imu_acc,
            sim_obs.q,
            sim_obs.dq,
            sim_obs.left_foot_contacts,
            sim_obs.right_foot_contacts,
        )
        self.nominal_z = 0.728
        self.step_count = 0
        self.prev_action.fill(0.0)
        self.scheduled_pushes = self.push_curriculum.schedule(
            self.rng, self.cfg.episode_duration_s
        )
        self.engine.disturbance.events = list(self.scheduled_pushes)
        self._episode_outcome_recorded = False
        self.last_baseline_q_des = None
        self.last_q_cmd = None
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
        targets = self.gait.compute_targets(
            sim_obs.time_s,
            vx_cmd=float(self.cmd[0]),
            vy_cmd=float(self.cmd[1]),
            wz_cmd=float(self.cmd[2]),
            est=st,
            q_curr=sim_obs.q,
        )
        self._last_obs = sim_obs
        self._last_est = st
        self._last_q_dcm = targets.q_des.copy()
        obs = self.build_obs(
            sim_obs,
            st,
            self._last_q_dcm,
            self.cmd,
            self.prev_action,
            self.gait.last_dcm_offset_xy,
        )
        return obs, {
            "time_s": sim_obs.time_s,
            "cmd": self.cmd.copy(),
            "push_level": self.push_level,
            "push_force_range_n": self.current_push_force_range(),
            "scheduled_pushes": _push_info(self.scheduled_pushes),
        }

    def _compute_reward(self, sim_obs: SimObservation, act: np.ndarray) -> tuple[float, dict[str, float]]:
        assert self._last_est is not None
        v_body = self._last_est.rot_wb.T @ sim_obs.pelvis_linvel
        vx, vy = float(v_body[0]), float(v_body[1])
        wz = float(sim_obs.imu_gyro[2])
        vel_err = (vx - self.cmd[0]) ** 2 + (vy - self.cmd[1]) ** 2 + 0.4 * (wz - self.cmd[2]) ** 2
        r_vel = 2.0 * float(np.exp(-4.0 * vel_err))

        roll, pitch = float(sim_obs.pelvis_rpy[0]), float(sim_obs.pelvis_rpy[1])
        r_upright = -4.5 * (roll ** 2 + pitch ** 2)
        r_height = -3.0 * ((float(sim_obs.pelvis_pos[2]) - self.nominal_z) ** 2)
        r_action = -0.05 * float(np.sum(act ** 2))
        r_rate = -0.08 * float(np.sum((act - self.prev_action) ** 2))
        r_alive = 0.6
        total = r_vel + r_upright + r_height + r_action + r_rate + r_alive
        return total, {
            "r_vel": r_vel,
            "r_upright": r_upright,
            "r_height": r_height,
            "r_action": r_action,
        }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        sim_obs = self._last_obs
        st = self._last_est
        assert sim_obs is not None and st is not None

        for _ in range(self.engine.decimation):
            st = self.est.update(
                sim_obs.imu_gyro,
                sim_obs.imu_acc,
                sim_obs.q,
                sim_obs.dq,
                sim_obs.left_foot_contacts,
                sim_obs.right_foot_contacts,
            )
            targets = self.gait.compute_targets(
                sim_obs.time_s,
                vx_cmd=float(self.cmd[0]),
                vy_cmd=float(self.cmd[1]),
                wz_cmd=float(self.cmd[2]),
                est=st,
                q_curr=sim_obs.q,
            )
            self._last_q_dcm = targets.q_des.copy()
            q_c, dq_c, kp, kd, t_ff = self.gait.balance.step(sim_obs.q, sim_obs.dq, sim_obs.imu_gyro, st, targets)
            # Apply the learned residual to the final PD target, keeping all
            # non-locomotion joints on the DCM/balance baseline exactly.
            self.last_baseline_q_des = q_c.copy()
            q_c[self.residual_idx] = np.clip(
                q_c[self.residual_idx] + self.cfg.residual_scale_rad * act,
                self.engine.q_min[self.residual_idx],
                self.engine.q_max[self.residual_idx],
            )
            self.last_q_cmd = q_c.copy()
            sim_obs = self.engine.step_pd(q_c, dq_c, kp, kd, t_ff)

        self._last_obs = sim_obs
        self._last_est = st
        self.step_count += 1

        reward, terms = self._compute_reward(sim_obs, act)
        self.prev_action = act.copy()

        bad_nan = bool(np.any(np.isnan(sim_obs.q)) or np.any(np.isnan(sim_obs.pelvis_pos)))
        fallen = bool(
            sim_obs.pelvis_pos[2] < 0.48
            or abs(sim_obs.pelvis_rpy[0]) > 0.65
            or abs(sim_obs.pelvis_rpy[1]) > 0.65
        )
        terminated = bad_nan or fallen
        truncated = self.step_count >= self.max_steps
        if (terminated or truncated) and not self._episode_outcome_recorded:
            self.push_curriculum.record_outcome(survived=bool(truncated and not terminated))
            self._episode_outcome_recorded = True
        obs = self.build_obs(
            sim_obs,
            st,
            self._last_q_dcm,
            self.cmd,
            self.prev_action,
            self.gait.last_dcm_offset_xy,
        )
        active_force = np.zeros(3, dtype=np.float64)
        for ev in self.scheduled_pushes:
            if ev.is_active(float(sim_obs.time_s)):
                active_force += np.asarray(ev.force_xyz, dtype=np.float64)
        info = {
            "time_s": sim_obs.time_s,
            "pelvis_z": float(sim_obs.pelvis_pos[2]),
            "pelvis_rpy": sim_obs.pelvis_rpy.copy(),
            "tilt_deg": float(np.degrees(max(abs(sim_obs.pelvis_rpy[0]), abs(sim_obs.pelvis_rpy[1])))),
            "reward_terms": terms,
            "push_level": self.push_level,
            "push_force_range_n": self.current_push_force_range(),
            "scheduled_pushes": _push_info(self.scheduled_pushes),
            "active_push_force_n": float(np.linalg.norm(active_force)),
            "residual_action": act.copy(),
        }
        return obs, float(reward), terminated, truncated, info
