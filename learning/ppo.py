"""Self-contained pure-NumPy MLP Actor-Critic PPO trainer with deterministic seeding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from learning.env import EnvConfig, HumanoidLocomotionEnv


@dataclass
class PPOConfig:
    """Hyperparameters for pure-NumPy PPO."""

    seed: int = 42
    hidden_dim: int = 64
    rollout_steps: int = 256
    num_updates: int = 4
    minibatch_size: int = 64
    ppo_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    max_grad_norm: float = 0.5


class RunningMeanStd:
    """Tracks running observation mean and variance."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-6)
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)


class MLPActorCritic:
    """2-hidden-layer Tanh Actor + Critic in pure NumPy with Adam."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64, seed: int = 42) -> None:
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)

        def ortho_w(fan_in: int, fan_out: int, gain: float) -> np.ndarray:
            a = rng.standard_normal((fan_in, fan_out))
            u, _, vt = np.linalg.svd(a, full_matrices=False)
            q = u if u.shape == (fan_in, fan_out) else vt
            return (gain * q).astype(np.float64)

        self.params: dict[str, np.ndarray] = {
            "a_w1": ortho_w(obs_dim, hidden_dim, np.sqrt(2.0)),
            "a_b1": np.zeros(hidden_dim, dtype=np.float64),
            "a_w2": ortho_w(hidden_dim, hidden_dim, np.sqrt(2.0)),
            "a_b2": np.zeros(hidden_dim, dtype=np.float64),
            "a_w3": ortho_w(hidden_dim, act_dim, 0.01),
            "a_b3": np.zeros(act_dim, dtype=np.float64),
            "log_std": np.full(act_dim, -1.2, dtype=np.float64),
            "c_w1": ortho_w(obs_dim, hidden_dim, np.sqrt(2.0)),
            "c_b1": np.zeros(hidden_dim, dtype=np.float64),
            "c_w2": ortho_w(hidden_dim, hidden_dim, np.sqrt(2.0)),
            "c_b2": np.zeros(hidden_dim, dtype=np.float64),
            "c_w3": ortho_w(hidden_dim, 1, 1.0),
            "c_b3": np.zeros(1, dtype=np.float64),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step = 0

    def forward_actor(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.tanh(x @ self.params["a_w1"] + self.params["a_b1"])
        h2 = np.tanh(h1 @ self.params["a_w2"] + self.params["a_b2"])
        mu = h2 @ self.params["a_w3"] + self.params["a_b3"]
        return mu, (x, h1, h2)

    def forward_critic(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h1 = np.tanh(x @ self.params["c_w1"] + self.params["c_b1"])
        h2 = np.tanh(h1 @ self.params["c_w2"] + self.params["c_b2"])
        val = (h2 @ self.params["c_w3"] + self.params["c_b3"]).squeeze(-1)
        return val, (x, h1, h2)

    def act(self, x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu, _ = self.forward_actor(x[None, :])
        val, _ = self.forward_critic(x[None, :])
        std = np.exp(self.params["log_std"])
        action = mu[0] + std * rng.standard_normal(self.act_dim)
        logp = -0.5 * np.sum(((action - mu[0]) / std) ** 2 + 2.0 * self.params["log_std"] + np.log(2.0 * np.pi))
        return action, np.array(logp, dtype=np.float64), val[0]

    def adam_update(self, grads: dict[str, np.ndarray], lr: float, max_grad_norm: float) -> None:
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        scale = min(1.0, max_grad_norm / max(norm, 1e-8))
        self._adam_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            g_s = g * scale
            self._m[k] = b1 * self._m[k] + (1.0 - b1) * g_s
            self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g_s ** 2)
            m_hat = self._m[k] / (1.0 - b1 ** self._adam_step)
            v_hat = self._v[k] / (1.0 - b2 ** self._adam_step)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        self.params["log_std"] = np.clip(self.params["log_std"], -3.0, 0.0)


class PPOTrainer:
    """Trains an OpenBiped locomotion policy with PPO and observation normalization."""

    def __init__(
        self,
        env_cfg: EnvConfig | None = None,
        ppo_cfg: PPOConfig | None = None,
        env: HumanoidLocomotionEnv | None = None,
    ) -> None:
        self.ppo_cfg = ppo_cfg or PPOConfig()
        # An explicit env (e.g. ResidualLocomotionEnv) takes precedence over env_cfg.
        self.env = env if env is not None else HumanoidLocomotionEnv(env_cfg, seed=self.ppo_cfg.seed)
        self.rng = np.random.default_rng(self.ppo_cfg.seed)
        self.obs_rms = RunningMeanStd((self.env.obs_dim,))
        self.ac = MLPActorCritic(
            obs_dim=self.env.obs_dim,
            act_dim=self.env.action_dim,
            hidden_dim=self.ppo_cfg.hidden_dim,
            seed=self.ppo_cfg.seed,
        )

    def train(self) -> dict[str, Any]:
        cfg = self.ppo_cfg
        obs_raw, _ = self.env.reset(seed=cfg.seed)
        history: list[dict[str, float]] = []

        for update in range(cfg.num_updates):
            obs_buf = np.zeros((cfg.rollout_steps, self.env.obs_dim), dtype=np.float64)
            act_buf = np.zeros((cfg.rollout_steps, self.env.action_dim), dtype=np.float64)
            logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float64)
            rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float64)
            done_buf = np.zeros(cfg.rollout_steps, dtype=np.float64)
            val_buf = np.zeros(cfg.rollout_steps, dtype=np.float64)

            ep_rewards: list[float] = []
            cur_ep_rew = 0.0
            for t in range(cfg.rollout_steps):
                self.obs_rms.update(obs_raw[None, :])
                obs_norm = self.obs_rms.normalize(obs_raw)
                act, logp, val = self.ac.act(obs_norm, self.rng)
                next_obs, rew, term, trunc, _ = self.env.step(act)

                obs_buf[t] = obs_norm
                act_buf[t] = act
                logp_buf[t] = logp
                rew_buf[t] = rew
                done_buf[t] = float(term or trunc)
                val_buf[t] = val
                cur_ep_rew += rew

                if term or trunc:
                    ep_rewards.append(cur_ep_rew)
                    cur_ep_rew = 0.0
                    obs_raw, _ = self.env.reset()
                else:
                    obs_raw = next_obs

            # GAE advantages
            next_val = float(self.ac.forward_critic(self.obs_rms.normalize(obs_raw)[None, :])[0][0])
            adv = np.zeros(cfg.rollout_steps, dtype=np.float64)
            last_gae = 0.0
            for t in reversed(range(cfg.rollout_steps)):
                next_non_term = 1.0 - done_buf[t]
                nv = next_val if t == cfg.rollout_steps - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * nv * next_non_term - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_term * last_gae
                adv[t] = last_gae
            ret = adv + val_buf
            adv = (adv - np.mean(adv)) / (np.std(adv) + 1e-8)

            # PPO epochs with analytical gradients
            mean_pg_loss = 0.0
            mean_vf_loss = 0.0
            n_batches = 0
            idx_all = np.arange(cfg.rollout_steps)
            for _ in range(cfg.ppo_epochs):
                self.rng.shuffle(idx_all)
                for start in range(0, cfg.rollout_steps, cfg.minibatch_size):
                    mb = idx_all[start : start + cfg.minibatch_size]
                    bx, ba, old_lp, badv, bret = obs_buf[mb], act_buf[mb], logp_buf[mb], adv[mb], ret[mb]
                    bs = float(len(mb))

                    # Actor forward & gradient
                    mu, (ax0, ah1, ah2) = self.ac.forward_actor(bx)
                    std = np.exp(self.ac.params["log_std"])
                    diff = (ba - mu) / (std ** 2)
                    new_lp = -0.5 * np.sum(((ba - mu) / std) ** 2 + 2.0 * self.ac.params["log_std"] + np.log(2.0 * np.pi), axis=1)
                    ratio = np.exp(new_lp - old_lp)
                    unclipped = ratio * badv
                    clipped = np.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * badv
                    use_unclipped = (unclipped <= clipped).astype(np.float64)
                    pg_loss = -float(np.mean(np.minimum(unclipped, clipped)))
                    mean_pg_loss += pg_loss

                    # d(pg_loss)/d(new_lp)
                    d_lp = -(use_unclipped * ratio * badv) / bs
                    d_mu = d_lp[:, None] * diff
                    d_logstd = np.sum(d_lp[:, None] * (((ba - mu) / std) ** 2 - 1.0), axis=0) - cfg.ent_coef

                    ga_w3 = ah2.T @ d_mu
                    ga_b3 = np.sum(d_mu, axis=0)
                    dh2 = (d_mu @ self.ac.params["a_w3"].T) * (1.0 - ah2 ** 2)
                    ga_w2 = ah1.T @ dh2
                    ga_b2 = np.sum(dh2, axis=0)
                    dh1 = (dh2 @ self.ac.params["a_w2"].T) * (1.0 - ah1 ** 2)
                    ga_w1 = ax0.T @ dh1
                    ga_b1 = np.sum(dh1, axis=0)

                    # Critic forward & gradient
                    vpred, (cx0, ch1, ch2) = self.ac.forward_critic(bx)
                    vf_err = vpred - bret
                    vf_loss = 0.5 * float(np.mean(vf_err ** 2))
                    mean_vf_loss += vf_loss
                    d_v = (cfg.vf_coef * vf_err / bs)[:, None]
                    gc_w3 = ch2.T @ d_v
                    gc_b3 = np.sum(d_v, axis=0)
                    dch2 = (d_v @ self.ac.params["c_w3"].T) * (1.0 - ch2 ** 2)
                    gc_w2 = ch1.T @ dch2
                    gc_b2 = np.sum(dch2, axis=0)
                    dch1 = (dch2 @ self.ac.params["c_w2"].T) * (1.0 - ch1 ** 2)
                    gc_w1 = cx0.T @ dch1
                    gc_b1 = np.sum(dch1, axis=0)

                    self.ac.adam_update(
                        {
                            "a_w1": ga_w1, "a_b1": ga_b1,
                            "a_w2": ga_w2, "a_b2": ga_b2,
                            "a_w3": ga_w3, "a_b3": ga_b3,
                            "log_std": d_logstd,
                            "c_w1": gc_w1, "c_b1": gc_b1,
                            "c_w2": gc_w2, "c_b2": gc_b2,
                            "c_w3": gc_w3, "c_b3": gc_b3,
                        },
                        lr=cfg.lr,
                        max_grad_norm=cfg.max_grad_norm,
                    )
                    n_batches += 1

            history.append(
                {
                    "update": float(update),
                    "mean_step_reward": float(np.mean(rew_buf)),
                    "mean_ep_reward": float(np.mean(ep_rewards)) if ep_rewards else float(cur_ep_rew),
                    "pg_loss": mean_pg_loss / max(n_batches, 1),
                    "vf_loss": mean_vf_loss / max(n_batches, 1),
                }
            )
        return {"history": history, "final_step_reward": history[-1]["mean_step_reward"]}
