"""Multiprocessing Vectorized PPO trainer & ONNX exporter for 14-DoF Residual Locomotion."""

from __future__ import annotations

import contextlib
import hashlib
import json
import multiprocessing as mp
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from learning.ppo import MLPActorCritic, RunningMeanStd
from learning.residual_env import ResidualEnvConfig, ResidualLocomotionEnv


@dataclass
class VecPPOConfig:
    """Hyperparameters for multi-worker CPU residual PPO."""

    seed: int = 42
    num_workers: int = 2
    steps_per_worker: int = 128
    num_updates: int = 12
    minibatch_size: int = 64
    ppo_epochs: int = 4
    hidden_dim: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.002
    max_grad_norm: float = 0.5


def _worker_loop(conn: Connection, cfg: ResidualEnvConfig, seed: int) -> None:
    env = ResidualLocomotionEnv(cfg=cfg, seed=seed)
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            obs, info = env.reset(seed=payload)
            conn.send((obs, info))
        elif cmd == "step":
            obs, rew, term, trunc, info = env.step(payload)
            if term or trunc:
                obs, _ = env.reset()
            conn.send((obs, rew, term or trunc, info))
        elif cmd == "close":
            conn.close()
            break


class SubprocVecResidualEnv:
    """Parallel CPU rollout collector using stdlib multiprocessing."""

    def __init__(self, num_workers: int, cfg: ResidualEnvConfig, base_seed: int = 42) -> None:
        self.num_workers = max(1, num_workers)
        self.cfg = cfg
        ctx = mp.get_context("spawn")
        self._parents: list[Connection] = []
        self._procs: list[mp.Process] = []
        for i in range(self.num_workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(target=_worker_loop, args=(c_conn, cfg, base_seed + i * 101), daemon=True)
            proc.start()
            c_conn.close()
            self._parents.append(p_conn)
            self._procs.append(proc)

        tmp_env = ResidualLocomotionEnv(cfg=cfg, seed=base_seed)
        self.obs_dim = tmp_env.obs_dim
        self.action_dim = tmp_env.action_dim
        self.residual_joint_names = tmp_env.residual_joint_names
        self.residual_default_q = tmp_env.engine.default_q[tmp_env.residual_idx].copy()
        self.control_hz = int(round(1.0 / (tmp_env.engine.dt * tmp_env.engine.decimation)))

    def reset(self) -> np.ndarray:
        for i, conn in enumerate(self._parents):
            conn.send(("reset", self.cfg.domain_rand and (1000 + i) or i))
        return np.stack([conn.recv()[0] for conn in self._parents], axis=0)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for conn, act in zip(self._parents, actions, strict=True):
            conn.send(("step", act))
        results = [conn.recv() for conn in self._parents]
        obs = np.stack([r[0] for r in results], axis=0)
        rews = np.array([r[1] for r in results], dtype=np.float64)
        dones = np.array([float(r[2]) for r in results], dtype=np.float64)
        infos = [r[3] for r in results]
        return obs, rews, dones, infos

    def close(self) -> None:
        for conn in self._parents:
            with contextlib.suppress(Exception):
                conn.send(("close", None))
        for proc in self._procs:
            proc.join(timeout=2.0)


class VecResidualPPOTrainer:
    """Trains a 14-DoF residual policy across SubprocVecResidualEnv workers."""

    def __init__(self, env_cfg: ResidualEnvConfig | None = None, ppo_cfg: VecPPOConfig | None = None) -> None:
        self.env_cfg = env_cfg or ResidualEnvConfig()
        self.ppo_cfg = ppo_cfg or VecPPOConfig()
        self.rng = np.random.default_rng(self.ppo_cfg.seed)
        self.vec = SubprocVecResidualEnv(
            num_workers=self.ppo_cfg.num_workers,
            cfg=self.env_cfg,
            base_seed=self.ppo_cfg.seed,
        )
        self.obs_rms = RunningMeanStd((self.vec.obs_dim,))
        self.ac = MLPActorCritic(
            obs_dim=self.vec.obs_dim,
            act_dim=self.vec.action_dim,
            hidden_dim=self.ppo_cfg.hidden_dim,
            seed=self.ppo_cfg.seed,
        )

    def train(self) -> dict[str, Any]:
        cfg = self.ppo_cfg
        W = self.vec.num_workers
        T = cfg.steps_per_worker
        obs_raw = self.vec.reset()
        history: list[dict[str, float]] = []

        try:
            for update in range(cfg.num_updates):
                obs_buf = np.zeros((T, W, self.vec.obs_dim), dtype=np.float64)
                act_buf = np.zeros((T, W, self.vec.action_dim), dtype=np.float64)
                logp_buf = np.zeros((T, W), dtype=np.float64)
                rew_buf = np.zeros((T, W), dtype=np.float64)
                done_buf = np.zeros((T, W), dtype=np.float64)
                val_buf = np.zeros((T, W), dtype=np.float64)

                for t in range(T):
                    self.obs_rms.update(obs_raw)
                    obs_norm = self.obs_rms.normalize(obs_raw)
                    acts = np.zeros((W, self.vec.action_dim), dtype=np.float64)
                    logps = np.zeros(W, dtype=np.float64)
                    vals = np.zeros(W, dtype=np.float64)
                    for w in range(W):
                        a, lp, v = self.ac.act(obs_norm[w], self.rng)
                        acts[w] = a
                        logps[w] = float(lp)
                        vals[w] = float(v)
                    obs_buf[t] = obs_norm
                    act_buf[t] = acts
                    logp_buf[t] = logps
                    val_buf[t] = vals
                    obs_raw, rews, dones, _ = self.vec.step(acts)
                    rew_buf[t] = rews
                    done_buf[t] = dones

                last_obs_norm = self.obs_rms.normalize(obs_raw)
                last_vals, _ = self.ac.forward_critic(last_obs_norm)

                adv_buf = np.zeros((T, W), dtype=np.float64)
                gae = np.zeros(W, dtype=np.float64)
                for t in reversed(range(T)):
                    next_val = last_vals if t == T - 1 else val_buf[t + 1]
                    next_nonterm = 1.0 - done_buf[t]
                    delta = rew_buf[t] + cfg.gamma * next_val * next_nonterm - val_buf[t]
                    gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterm * gae
                    adv_buf[t] = gae
                ret_buf = adv_buf + val_buf

                N = T * W
                b_obs = obs_buf.reshape(N, self.vec.obs_dim)
                b_act = act_buf.reshape(N, self.vec.action_dim)
                b_logp = logp_buf.reshape(N)
                b_adv = adv_buf.reshape(N)
                b_ret = ret_buf.reshape(N)
                b_adv = (b_adv - np.mean(b_adv)) / (np.std(b_adv) + 1e-8)

                indices = np.arange(N)
                for _ in range(cfg.ppo_epochs):
                    self.rng.shuffle(indices)
                    for start in range(0, N, cfg.minibatch_size):
                        mb = indices[start : start + cfg.minibatch_size]
                        if len(mb) < 8:
                            continue
                        self._ppo_step(b_obs[mb], b_act[mb], b_logp[mb], b_adv[mb], b_ret[mb])

                history.append({"update": float(update + 1), "mean_step_reward": float(np.mean(rew_buf))})
        finally:
            self.vec.close()

        return {
            "updates": len(history),
            "final_step_reward": history[-1]["mean_step_reward"] if history else 0.0,
            "history": history,
        }

    def _ppo_step(
        self,
        mb_obs: np.ndarray,
        mb_act: np.ndarray,
        mb_logp_old: np.ndarray,
        mb_adv: np.ndarray,
        mb_ret: np.ndarray,
    ) -> None:
        cfg = self.ppo_cfg
        n = float(mb_obs.shape[0])
        mu, (ax, ah1, ah2) = self.ac.forward_actor(mb_obs)
        val, (cx, ch1, ch2) = self.ac.forward_critic(mb_obs)
        log_std = self.ac.params["log_std"]
        std = np.exp(log_std)
        inv_var = 1.0 / (std ** 2)

        diff = mb_act - mu
        logp = -0.5 * np.sum((diff ** 2) * inv_var + 2.0 * log_std + np.log(2.0 * np.pi), axis=1)
        ratio = np.exp(np.clip(logp - mb_logp_old, -5.0, 5.0))
        surr1 = ratio * mb_adv
        surr2 = np.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * mb_adv
        use_unclipped = (surr1 <= surr2) | ((ratio >= 1.0 - cfg.clip_eps) & (ratio <= 1.0 + cfg.clip_eps))

        dloss_dlogp = np.where(use_unclipped, -ratio * mb_adv, 0.0) / n
        dloss_dmu = dloss_dlogp[:, None] * (diff * inv_var)
        dloss_dlogstd = np.sum(dloss_dlogp[:, None] * ((diff ** 2) * inv_var - 1.0), axis=0) - cfg.ent_coef

        d_a_w3 = ah2.T @ dloss_dmu
        d_a_b3 = np.sum(dloss_dmu, axis=0)
        d_ah2 = (dloss_dmu @ self.ac.params["a_w3"].T) * (1.0 - ah2 ** 2)
        d_a_w2 = ah1.T @ d_ah2
        d_a_b2 = np.sum(d_ah2, axis=0)
        d_ah1 = (d_ah2 @ self.ac.params["a_w2"].T) * (1.0 - ah1 ** 2)
        d_a_w1 = ax.T @ d_ah1
        d_a_b1 = np.sum(d_ah1, axis=0)

        dloss_dval = cfg.vf_coef * (val - mb_ret)[:, None] / n
        d_c_w3 = ch2.T @ dloss_dval
        d_c_b3 = np.sum(dloss_dval, axis=0)
        d_ch2 = (dloss_dval @ self.ac.params["c_w3"].T) * (1.0 - ch2 ** 2)
        d_c_w2 = ch1.T @ d_ch2
        d_c_b2 = np.sum(d_ch2, axis=0)
        d_ch1 = (d_ch2 @ self.ac.params["c_w2"].T) * (1.0 - ch1 ** 2)
        d_c_w1 = cx.T @ d_ch1
        d_c_b1 = np.sum(d_ch1, axis=0)

        self.ac.adam_update(
            {
                "a_w1": d_a_w1, "a_b1": d_a_b1, "a_w2": d_a_w2, "a_b2": d_a_b2,
                "a_w3": d_a_w3, "a_b3": d_a_b3, "log_std": dloss_dlogstd,
                "c_w1": d_c_w1, "c_b1": d_c_b1, "c_w2": d_c_w2, "c_b2": d_c_b2,
                "c_w3": d_c_w3, "c_b3": d_c_b3,
            },
            lr=cfg.lr,
            max_grad_norm=cfg.max_grad_norm,
        )


def export_residual_onnx(trainer: VecResidualPPOTrainer, out_path: Path) -> Path:
    """Export 14-DoF Residual PPO actor + RMS normalizer to ONNX with embedded metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = trainer.ac.params
    obs_dim = trainer.vec.obs_dim
    act_dim = trainer.vec.action_dim

    obs_mean = trainer.obs_rms.mean.astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(trainer.obs_rms.var + 1e-8)).astype(np.float32)

    initializers = [
        numpy_helper.from_array(obs_mean, name="obs_mean"),
        numpy_helper.from_array(obs_inv_std, name="obs_inv_std"),
        numpy_helper.from_array(np.array(-10.0, dtype=np.float32), name="clip_lo"),
        numpy_helper.from_array(np.array(10.0, dtype=np.float32), name="clip_hi"),
        numpy_helper.from_array(np.array(-1.0, dtype=np.float32), name="act_lo"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="act_hi"),
        numpy_helper.from_array(p["a_w1"].astype(np.float32), name="w1"),
        numpy_helper.from_array(p["a_b1"].astype(np.float32), name="b1"),
        numpy_helper.from_array(p["a_w2"].astype(np.float32), name="w2"),
        numpy_helper.from_array(p["a_b2"].astype(np.float32), name="b2"),
        numpy_helper.from_array(p["a_w3"].astype(np.float32), name="w3"),
        numpy_helper.from_array(p["a_b3"].astype(np.float32), name="b3"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_centered"]),
        helper.make_node("Mul", ["obs_centered", "obs_inv_std"], ["obs_scaled"]),
        helper.make_node("Clip", ["obs_scaled", "clip_lo", "clip_hi"], ["obs_norm"]),
        helper.make_node("MatMul", ["obs_norm", "w1"], ["z1"]),
        helper.make_node("Add", ["z1", "b1"], ["z1b"]),
        helper.make_node("Tanh", ["z1b"], ["h1"]),
        helper.make_node("MatMul", ["h1", "w2"], ["z2"]),
        helper.make_node("Add", ["z2", "b2"], ["z2b"]),
        helper.make_node("Tanh", ["z2b"], ["h2"]),
        helper.make_node("MatMul", ["h2", "w3"], ["z3"]),
        helper.make_node("Add", ["z3", "b3"], ["raw_act"]),
        helper.make_node("Clip", ["raw_act", "act_lo", "act_hi"], ["action"]),
    ]
    graph = helper.make_graph(
        nodes,
        "openbiped_residual_14dof_actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, act_dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9

    meta: dict[str, Any] = {
        "robot": "openbiped",
        "mode": "residual_14dof",
        "joint_order": trainer.vec.residual_joint_names,
        "default_q": trainer.vec.residual_default_q.tolist(),
        "action_scale_rad": trainer.env_cfg.residual_scale_rad,
        "control_hz": trainer.vec.control_hz,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
    }
    for k, v in meta.items():
        prop = model.metadata_props.add()
        prop.key = k
        prop.value = json.dumps(v) if isinstance(v, (list, dict)) else str(v)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    meta["model_sha256"] = hashlib.sha256(out_path.read_bytes()).hexdigest()
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_path
