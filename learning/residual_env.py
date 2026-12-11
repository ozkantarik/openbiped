"""14-DoF residual PPO environment with a torso push-recovery curriculum.

The residual policy does not command the whole robot from scratch.  A
Capture-Point/DCM-equivalent baseline -- the existing LIPM gait planner
(``control.gait_planner.LIPMGaitPlanner``) feeding the whole-body balance
controller's ankle/hip strategy -- produces the nominal joint targets, and
the learned policy only adds a bounded residual on the 14 locomotion DoFs
(12 leg joints + ``waist_yaw``/``waist_pitch``, derived from
``config/robot_spec.yaml`` via ``HumanoidKinematics``).  All other joints
follow the baseline exactly, and every command still passes through the
500 Hz PD + torque-clamping stage in ``sim.engine.MuJoCoEngine.step_pd``.

During rollouts the environment injects random horizontal torso impulses
(10-25 N by default, applied to ``torso_link`` through the existing
``sim.disturbance`` scheduler).  Difficulty is a curriculum: the force
range widens upward and the minimum spacing between pushes shrinks as the
level rises, the level rises after consecutive survived episodes and drops
after a fall, so PPO first learns reactive hip/ankle reflexes against
gentle pushes before facing the full 25 N impulses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from control.gait_planner import LIPMGaitPlanner
from control.state_estimator import FloatingBaseEstimator
from learning.env import EnvConfig, HumanoidLocomotionEnv
from sim.disturbance import PushEvent

RESIDUAL_ACTION_DIM = 14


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


@dataclass
class ResidualEnvConfig(EnvConfig):
    """EnvConfig plus the residual action scale and push-recovery curriculum."""

    vx_cmd_range: tuple[float, float] = (0.0, 0.25)
    vy_cmd_range: tuple[float, float] = (-0.05, 0.05)
    wz_cmd_range: tuple[float, float] = (-0.15, 0.15)
    residual_scale_rad: float = 0.15
    push_curriculum: PushCurriculumConfig = field(default_factory=PushCurriculumConfig)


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


class ResidualLocomotionEnv(HumanoidLocomotionEnv):
    """50 Hz residual locomotion env: DCM/LIPM baseline + 14-DoF learned residual."""

    def __init__(self, cfg: ResidualEnvConfig | EnvConfig | None = None, seed: int = 0) -> None:
        if cfg is None:
            residual_cfg = ResidualEnvConfig()
        elif isinstance(cfg, ResidualEnvConfig):
            residual_cfg = cfg
        else:  # a plain EnvConfig: keep its settings, add residual/curriculum defaults
            residual_cfg = ResidualEnvConfig(
                episode_duration_s=cfg.episode_duration_s,
                action_scale_rad=cfg.action_scale_rad,
                vx_cmd_range=cfg.vx_cmd_range,
                vy_cmd_range=cfg.vy_cmd_range,
                wz_cmd_range=cfg.wz_cmd_range,
                use_gravity_feedforward=cfg.use_gravity_feedforward,
                domain_rand=cfg.domain_rand,
            )
        super().__init__(residual_cfg, seed=seed)
        self.residual_cfg = residual_cfg
        self.cfg = residual_cfg

        # 14 locomotion DoFs derived from the spec (never hardcoded indices):
        # both legs (hip/knee/ankle) plus waist yaw/pitch.
        self.residual_joint_indices: list[int] = (
            list(self.kin.leg_indices["left"])
            + list(self.kin.leg_indices["right"])
            + [self.kin.jidx["waist_yaw"], self.kin.jidx["waist_pitch"]]
        )
        self.residual_joint_names: list[str] = [self.kin.joint_names[i] for i in self.residual_joint_indices]
        self.action_dim = len(self.residual_joint_indices)
        # Same layout as the full env, but prev_action is the 14-dim residual.
        self.obs_dim = 11 + 2 * self.nu + self.action_dim
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)

        self.gait = LIPMGaitPlanner(self.kin)
        self.estimator = FloatingBaseEstimator(self.kin, dt=self.engine.dt)
        self.push_curriculum = PushCurriculum(residual_cfg.push_curriculum)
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

    def reset(
        self, seed: int | None = None, cmd: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, cmd=cmd)
        self.gait.reset()
        sim_obs = self._last_obs
        assert sim_obs is not None
        self.estimator.reset(init_z=float(sim_obs.pelvis_pos[2]), init_rpy=sim_obs.pelvis_rpy)

        self.scheduled_pushes = self.push_curriculum.schedule(
            self.rng, self.cfg.episode_duration_s
        )
        self.engine.disturbance.events = list(self.scheduled_pushes)
        self._episode_outcome_recorded = False
        self.last_baseline_q_des = None
        self.last_q_cmd = None
        info.update(
            {
                "push_level": self.push_level,
                "push_force_range_n": self.current_push_force_range(),
                "scheduled_pushes": _push_info(self.scheduled_pushes),
            }
        )
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_raw = np.asarray(action, dtype=np.float64)
        if act_raw.size != self.action_dim:
            raise ValueError(f"residual action must have {self.action_dim} entries, got {act_raw.size}")
        act = np.clip(act_raw.reshape(self.action_dim), -1.0, 1.0)
        if self._last_obs is None:
            raise RuntimeError("ResidualLocomotionEnv.step() called before reset()")

        sim_obs = self._last_obs
        for _ in range(self.engine.decimation):
            est = self.estimator.update(
                sim_obs.imu_gyro,
                sim_obs.imu_acc,
                sim_obs.q,
                sim_obs.dq,
                sim_obs.left_foot_contacts,
                sim_obs.right_foot_contacts,
            )
            q_cmd, dq_cmd, kp, kd, t_ff = self.gait.step(
                sim_obs.time_s,
                sim_obs.q,
                sim_obs.dq,
                sim_obs.imu_gyro,
                est,
                vx_cmd=float(self.cmd[0]),
                vy_cmd=float(self.cmd[1]),
                wz_cmd=float(self.cmd[2]),
            )
            self.last_baseline_q_des = q_cmd.copy()
            q_cmd[self.residual_joint_indices] += self.cfg.residual_scale_rad * act
            q_cmd = np.clip(q_cmd, self.engine.q_min, self.engine.q_max)
            self.last_q_cmd = q_cmd.copy()
            sim_obs = self.engine.step_pd(q_cmd, dq_cmd, kp, kd, t_ff)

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
        if (terminated or truncated) and not self._episode_outcome_recorded:
            self.push_curriculum.record_outcome(survived=bool(truncated and not terminated))
            self._episode_outcome_recorded = True

        active_force = np.zeros(3, dtype=np.float64)
        for ev in self.scheduled_pushes:
            if ev.is_active(float(sim_obs.time_s)):
                active_force += np.asarray(ev.force_xyz, dtype=np.float64)
        info = {
            "time_s": sim_obs.time_s,
            "pelvis_z": float(sim_obs.pelvis_pos[2]),
            "pelvis_rpy": sim_obs.pelvis_rpy.copy(),
            "reward_terms": terms,
            "push_level": self.push_level,
            "push_force_range_n": self.current_push_force_range(),
            "scheduled_pushes": _push_info(self.scheduled_pushes),
            "active_push_force_n": float(np.linalg.norm(active_force)),
            "residual_action": act.copy(),
        }
        obs = self._build_obs(sim_obs)
        return obs, float(reward), terminated, truncated, info
