"""Gate 4 tests for RL locomotion environment, PPO training, ONNX export, and Sim2Sim runner."""

from pathlib import Path

import numpy as np

from control.policy_runner import ONNXPolicyRunner
from learning.env import EnvConfig, HumanoidLocomotionEnv
from learning.export_onnx import export_policy_to_onnx
from learning.ppo import PPOConfig, PPOTrainer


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
