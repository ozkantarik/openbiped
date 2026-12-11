"""Gate 4 tests for RL locomotion environment, PPO training, ONNX export, and Sim2Sim runner."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from control.policy_runner import ONNXPolicyRunner
from learning.env import EnvConfig, HumanoidLocomotionEnv
from learning.export_onnx import export_policy_to_onnx
from learning.ppo import PPOConfig, PPOTrainer
from learning.residual_env import (
    PushCurriculum,
    PushCurriculumConfig,
    ResidualEnvConfig,
    ResidualLocomotionEnv,
)


def test_env_reset_step_and_rewards() -> None:
    env = HumanoidLocomotionEnv(EnvConfig(episode_duration_s=1.0), seed=7)
    obs, info = env.reset()
    assert obs.shape == (env.obs_dim,)
    assert not np.any(np.isnan(obs))
    next_obs, rew, term, trunc, info2 = env.step(np.zeros(env.action_dim))
    assert next_obs.shape == (env.obs_dim,)
    assert np.isfinite(rew)
    assert not term and not trunc
    assert info2["pelvis_z"] > 0.65


def test_ppo_smoke_export_and_sim2sim_onnx(tmp_path: Path) -> None:
    # Deterministic seed check
    t1 = PPOTrainer(
        EnvConfig(episode_duration_s=2.0),
        PPOConfig(seed=99, rollout_steps=64, num_updates=2, minibatch_size=32, ppo_epochs=2),
    )
    res1 = t1.train()
    assert np.isfinite(res1["final_step_reward"])

    t2 = PPOTrainer(
        EnvConfig(episode_duration_s=2.0),
        PPOConfig(seed=99, rollout_steps=64, num_updates=2, minibatch_size=32, ppo_epochs=2),
    )
    res2 = t2.train()
    assert np.isclose(res1["final_step_reward"], res2["final_step_reward"], atol=1e-6)

    onnx_path = export_policy_to_onnx(t1, tmp_path / "openbiped_policy.onnx")
    assert onnx_path.is_file()
    assert onnx_path.with_suffix(".meta.json").is_file()

    runner = ONNXPolicyRunner(onnx_path)
    stats = runner.run_sim_rollout(duration_s=5.0, cmd=(0.2, 0.0, 0.0))
    assert stats["steps"] == 250
    assert stats["mean_inference_ms"] < 2.0, f"Inference too slow: {stats['mean_inference_ms']} ms"
    assert stats["min_pelvis_z"] > 0.50, f"Robot collapsed during ONNX rollout: {stats['min_pelvis_z']}"


def test_push_curriculum_bounds_schedule_and_adaptation() -> None:
    curr = PushCurriculum(PushCurriculumConfig())
    ranges = [curr.force_range(level) for level in range(curr.cfg.max_level + 1)]
    for lo, hi in ranges:
        assert 10.0 <= lo <= hi <= 25.0
    assert ranges == sorted(ranges)
    assert ranges[-1][1] == 25.0
    intervals = [curr.mean_interval_s(level) for level in range(curr.cfg.max_level + 1)]
    assert intervals == sorted(intervals, reverse=True)

    events = curr.schedule(np.random.default_rng(11), episode_duration_s=10.0)
    assert len(events) >= 2
    for ev in events:
        assert ev.body_name == "torso_link"
        assert ev.duration_s == 0.1
        assert ev.force_xyz[2] == 0.0
        assert 10.0 <= float(np.linalg.norm(ev.force_xyz)) <= 25.0
        assert ev.start_s >= 0.0 and ev.start_s + ev.duration_s <= 10.0
    gaps = [b.start_s - a.start_s for a, b in zip(events, events[1:], strict=False)]
    assert min(gaps) >= 0.8 * curr.cfg.min_interval_s

    same_seed = PushCurriculum().schedule(np.random.default_rng(11), episode_duration_s=10.0)
    assert [(e.start_s, e.force_xyz) for e in same_seed] == [(e.start_s, e.force_xyz) for e in events]
    assert PushCurriculum(PushCurriculumConfig(enabled=False)).schedule(
        np.random.default_rng(11), episode_duration_s=10.0
    ) == []

    adapted = PushCurriculum(PushCurriculumConfig(successes_per_level=2))
    assert adapted.record_outcome(survived=True) == 0
    assert adapted.record_outcome(survived=True) == 1
    assert adapted.record_outcome(survived=False) == 0
    assert adapted.record_outcome(survived=False) == 0


def test_residual_env_push_rollout_and_curriculum() -> None:
    # Keep the zero-residual stability check inside the DCM baseline's stable
    # horizon; the learned residual is what extends push recovery beyond this.
    env = ResidualLocomotionEnv(ResidualEnvConfig(episode_duration_s=1.5), seed=7)
    assert env.action_dim == 14
    assert len(env.residual_joint_names) == 14
    assert "left_ankle_pitch" in env.residual_joint_names
    assert "right_hip_roll" in env.residual_joint_names

    obs, info = env.reset(seed=7, cmd=np.array([0.12, 0.0, 0.0]))
    assert obs.shape == (env.obs_dim,)
    assert not np.any(np.isnan(obs))
    pushes = info["scheduled_pushes"]
    assert len(pushes) >= 1
    for push in pushes:
        assert push["body_name"] == "torso_link"
        assert 10.0 <= push["force_n"] <= 25.0
        assert push["force_xyz"][2] == 0.0
    assert [e.start_s for e in env.engine.disturbance.events] == [p["start_s"] for p in pushes]

    terminated = truncated = False
    for _ in range(env.max_steps):
        obs, rew, terminated, truncated, step_info = env.step(np.zeros(env.action_dim))
        assert np.isfinite(rew)
        assert not np.any(np.isnan(obs))
        if terminated or truncated:
            break
    assert truncated and not terminated
    assert step_info["pelvis_z"] > 0.60

    # Residual commands are clipped and never touch non-locomotion joints.
    env.reset(cmd=np.array([0.12, 0.0, 0.0]))
    env.step(np.full(env.action_dim, 5.0))
    assert float(np.max(np.abs(env.prev_action))) <= 1.0
    assert env.last_q_cmd is not None and env.last_baseline_q_des is not None
    assert np.all(env.last_q_cmd >= env.engine.q_min) and np.all(env.last_q_cmd <= env.engine.q_max)
    outside = [i for i in range(env.nu) if i not in env.residual_joint_indices]
    diff = np.abs(env.last_q_cmd - env.last_baseline_q_des)
    assert float(np.max(diff[outside])) == 0.0
    assert float(np.max(diff[env.residual_joint_indices])) <= env.cfg.residual_scale_rad + 1e-9

    # Two survived short episodes raise the curriculum level for the next episode.
    short = ResidualLocomotionEnv(ResidualEnvConfig(episode_duration_s=1.0), seed=3)
    for expected_level in (0, 1):
        short.reset(cmd=np.array([0.12, 0.0, 0.0]))
        for _ in range(short.max_steps):
            _, _, term, trunc, _ = short.step(np.zeros(short.action_dim))
            if term or trunc:
                break
        assert trunc and not term
        assert short.push_level == expected_level


def test_residual_ppo_smoke_export(tmp_path: Path) -> None:
    def make_trainer() -> PPOTrainer:
        env = ResidualLocomotionEnv(ResidualEnvConfig(episode_duration_s=4.0), seed=99)
        return PPOTrainer(
            ppo_cfg=PPOConfig(seed=99, rollout_steps=64, num_updates=2, minibatch_size=32, ppo_epochs=2),
            env=env,
        )

    trainer = make_trainer()
    result = trainer.train()
    assert np.isfinite(result["final_step_reward"])
    assert np.isclose(
        make_trainer().train()["final_step_reward"], result["final_step_reward"], atol=1e-6
    )

    onnx_path = export_policy_to_onnx(trainer, tmp_path / "openbiped_residual_walk.onnx")
    assert onnx_path.is_file()
    meta = json.loads(onnx_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["policy_type"] == "residual"
    assert meta["act_dim"] == 14
    assert meta["joint_order"] == trainer.env.residual_joint_names
    assert meta["push_curriculum"]["force_min_n"] == 10.0
    assert meta["push_curriculum"]["force_max_n"] == 25.0

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = session.run(None, {"obs": np.zeros((1, trainer.env.obs_dim), dtype=np.float32)})[0]
    assert out.shape == (1, 14)
    assert np.all(np.isfinite(out))
