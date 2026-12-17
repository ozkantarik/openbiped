"""LeRobot-compatible episode exporter & lightweight NumPy->ONNX Behavior Cloning trainer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from control.gait_planner import LIPMGaitPlanner
from control.kinematics import HumanoidKinematics
from control.state_estimator import FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL
from perception.camera import EgocentricDepthCamera
from sim.household_env import HouseholdSimEnv


@dataclass
class LeRobotDatasetConfig:
    """Metadata layout for LeRobot v2-compatible trajectory archives."""

    fps: int = 50
    robot_type: str = "openbiped"
    chunk_size: int = 1000


class LeRobotDatasetExporter:
    """Export real-time MuJoCo/HAL rollouts into LeRobot-compatible chunks and JSONL manifests."""

    def __init__(self, out_dir: Path | str, cfg: LeRobotDatasetConfig | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.cfg = cfg or LeRobotDatasetConfig()
        self.meta_dir = self.out_dir / "meta"
        self.data_dir = self.out_dir / "data" / "chunk-000"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._episodes: list[dict[str, Any]] = []
        self._tasks: dict[str, int] = {}
        self._state_dim: int | None = None
        self._action_dim: int | None = None
        self._load_existing()

    def _load_existing(self) -> None:
        ep_file = self.meta_dir / "episodes.jsonl"
        tk_file = self.meta_dir / "tasks.jsonl"
        if ep_file.exists():
            self._episodes = [
                json.loads(line) for line in ep_file.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        if tk_file.exists():
            for line in tk_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._tasks[str(rec["task"])] = int(rec["task_index"])

    def add_episode(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        task: str,
        timestamps_s: np.ndarray | None = None,
        ego_depth: np.ndarray | None = None,
    ) -> int:
        s_arr = np.asarray(states, dtype=np.float32)
        a_arr = np.asarray(actions, dtype=np.float32)
        if s_arr.ndim != 2 or a_arr.ndim != 2 or s_arr.shape[0] != a_arr.shape[0] or s_arr.shape[0] == 0:
            raise ValueError(f"Invalid episode shapes: states={s_arr.shape}, actions={a_arr.shape}")
        if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(a_arr))):
            raise ValueError("Non-finite values in episode states/actions")

        n = int(s_arr.shape[0])
        self._state_dim = int(s_arr.shape[1])
        self._action_dim = int(a_arr.shape[1])

        if timestamps_s is None:
            ts_arr = (np.arange(n, dtype=np.float32) / float(self.cfg.fps)).astype(np.float32)
        else:
            ts_arr = np.asarray(timestamps_s, dtype=np.float32)

        if task not in self._tasks:
            self._tasks[task] = len(self._tasks)
        ep_idx = len(self._episodes)

        payload: dict[str, np.ndarray] = {
            "observation.state": s_arr,
            "action": a_arr,
            "timestamp": ts_arr,
            "episode_index": np.full((n,), ep_idx, dtype=np.int64),
            "frame_index": np.arange(n, dtype=np.int64),
        }
        if ego_depth is not None:
            payload["observation.images.ego_depth"] = np.asarray(ego_depth, dtype=np.float32)

        ep_path = self.data_dir / f"episode_{ep_idx:06d}.npz"
        np.savez_compressed(ep_path, **payload)

        self._episodes.append(
            {
                "episode_index": ep_idx,
                "tasks": [task],
                "length": n,
                "data_path": f"data/chunk-000/episode_{ep_idx:06d}.npz",
            }
        )
        self._flush_manifests()
        return ep_idx

    def _flush_manifests(self) -> None:
        (self.meta_dir / "episodes.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in self._episodes),
            encoding="utf-8",
        )
        (self.meta_dir / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": idx, "task": t}) + "\n" for t, idx in self._tasks.items()),
            encoding="utf-8",
        )
        total_frames = int(sum(int(e["length"]) for e in self._episodes))
        features: dict[str, Any] = {
            "observation.state": {"dtype": "float32", "shape": [self._state_dim or 0]},
            "action": {"dtype": "float32", "shape": [self._action_dim or 0]},
        }
        if any(Path(self.data_dir).glob("*.npz")):
            sample_p = sorted(Path(self.data_dir).glob("*.npz"))[-1]
            with np.load(sample_p) as npz:
                if "observation.images.ego_depth" in npz:
                    features["observation.images.ego_depth"] = {"dtype": "float32", "shape": [36, 48]}
        info = {
            "codebase_version": "v2.0-openbiped",
            "robot_type": self.cfg.robot_type,
            "fps": self.cfg.fps,
            "total_episodes": len(self._episodes),
            "total_frames": total_frames,
            "total_tasks": len(self._tasks),
            "chunks_size": self.cfg.chunk_size,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.npz",
            "features": features,
        }
        (self.meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    def record_walk_demo(
        self,
        vx: float = 0.14,
        pelvis_z_m: float | None = None,
        duration_s: float = 1.6,
        task: str | None = None,
        include_depth: bool = False,
    ) -> int:
        """Roll out closed-loop LIPM/DCM gait in MuJoCo and append an episode."""
        env = HouseholdSimEnv(scene="kitchen")
        snap = env.reset()
        hal = MuJoCoHAL(engine=env.engine)
        hal._last_obs = snap.robot_obs
        hal.safety.reset_estop()
        hal.safety.heartbeat(snap.time_s)

        kin = HumanoidKinematics()
        est = FloatingBaseEstimator(kin, dt=env.engine.dt)
        est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        gait = LIPMGaitPlanner(kin)
        cam = EgocentricDepthCamera(env.engine.model, width=48, height=36) if include_depth else None

        decimation = max(1, int(round((1.0 / self.cfg.fps) / env.engine.dt)))
        steps = max(decimation, int(round(duration_s / env.engine.dt)))
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        ts: list[float] = []
        depths: list[np.ndarray] = []

        t0 = snap.time_s
        for idx in range(steps):
            cur = hal.read_sensors()
            st = est.update(
                cur.imu_gyro,
                cur.imu_acc,
                cur.q,
                cur.dq,
                cur.foot_contacts_left,
                cur.foot_contacts_right,
            )
            qc, dqc, kp, kd, tff = gait.step(
                cur.timestamp_s - t0,
                cur.q,
                cur.dq,
                cur.imu_gyro,
                st,
                vx_cmd=vx,
                pelvis_z_m=pelvis_z_m,
            )
            if idx % decimation == 0:
                target_pz = gait.cfg.nominal_pelvis_z_m if pelvis_z_m is None else float(pelvis_z_m)
                phase = ((float(cur.timestamp_s - t0) % gait.cfg.step_period_s) / gait.cfg.step_period_s) * 2.0 * np.pi
                s_vec = np.concatenate(
                    [cur.q, cur.dq, st.rpy, [float(st.pelvis_pos[2]), vx, target_pz, np.sin(phase), np.cos(phase)]]
                ).astype(np.float32)
                states.append(s_vec)
                actions.append(qc.astype(np.float32))
                ts.append(float(cur.timestamp_s - t0))
                if cam is not None:
                    depths.append(cam.capture(env.engine.data, add_noise=False).depth_m.astype(np.float32))
            hal.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))

        label = task or (f"squat_walk_z{pelvis_z_m:.2f}" if pelvis_z_m is not None else "bipedal_walk")
        return self.add_episode(
            states=np.stack(states, axis=0),
            actions=np.stack(actions, axis=0),
            task=label,
            timestamps_s=np.asarray(ts, dtype=np.float32),
            ego_depth=np.stack(depths, axis=0) if depths else None,
        )


def train_bc_and_export_onnx(
    dataset_dir: Path | str,
    out_onnx_path: Path | str,
    epochs: int = 35,
    lr: float = 4e-3,
    hidden: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a pure-NumPy MLP Behavioral Cloning policy on LeRobot chunks and export verified ONNX."""
    ds_dir = Path(dataset_dir)
    out_path = Path(out_onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ep_files = sorted((ds_dir / "data").glob("chunk-*/*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No LeRobot episode .npz files found under {ds_dir / 'data'}")

    xs, ys = [], []
    for p in ep_files:
        with np.load(p) as npz:
            xs.append(np.asarray(npz["observation.state"], dtype=np.float64))
            ys.append(np.asarray(npz["action"], dtype=np.float64))
    X = np.concatenate(xs, axis=0)
    Y = np.concatenate(ys, axis=0)
    n_samples, obs_dim = X.shape
    act_dim = Y.shape[1]

    x_mean = X.mean(axis=0)
    x_inv_std = 1.0 / np.maximum(X.std(axis=0), 1e-4)
    X_n = np.clip((X - x_mean) * x_inv_std, -10.0, 10.0)

    y_mean = Y.mean(axis=0)
    y_scale = np.maximum(np.max(np.abs(Y - y_mean), axis=0), 1e-3)
    Y_n = np.clip((Y - y_mean) / y_scale, -0.999, 0.999)

    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, np.sqrt(1.0 / obs_dim), size=(obs_dim, hidden))
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, hidden))
    b2 = np.zeros(hidden, dtype=np.float64)
    w3 = rng.normal(0.0, 0.02, size=(hidden, act_dim))
    b3 = np.zeros(act_dim, dtype=np.float64)

    params = [w1, b1, w2, b2, w3, b3]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    batch_size = min(64, n_samples)
    step_i = 0

    for _ in range(max(1, epochs)):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_n[idx], Y_n[idx]
            h1 = np.tanh(xb @ w1 + b1)
            h2 = np.tanh(h1 @ w2 + b2)
            pred = np.tanh(h2 @ w3 + b3)

            err = pred - yb
            d_pred = (2.0 / (xb.shape[0] * act_dim)) * err
            d_z3 = d_pred * (1.0 - pred * pred)
            gw3 = h2.T @ d_z3
            gb3 = d_z3.sum(axis=0)
            d_h2 = d_z3 @ w3.T
            d_z2 = d_h2 * (1.0 - h2 * h2)
            gw2 = h1.T @ d_z2
            gb2 = d_z2.sum(axis=0)
            d_h1 = d_z2 @ w2.T
            d_z1 = d_h1 * (1.0 - h1 * h1)
            gw1 = xb.T @ d_z1
            gb1 = d_z1.sum(axis=0)

            step_i += 1
            for p_arr, g_arr, ma, va in zip(params, [gw1, gb1, gw2, gb2, gw3, gb3], m_adam, v_adam, strict=True):
                ma[:] = beta1 * ma + (1.0 - beta1) * g_arr
                va[:] = beta2 * va + (1.0 - beta2) * (g_arr * g_arr)
                m_hat = ma / (1.0 - beta1**step_i)
                v_hat = va / (1.0 - beta2**step_i)
                p_arr -= lr * m_hat / (np.sqrt(v_hat) + eps)

    pred_final = np.tanh(np.tanh(X_n @ w1 + b1) @ w2 + b2) @ w3 + b3
    pred_rad = np.tanh(pred_final) * y_scale + y_mean
    mse_rad2 = float(np.mean((pred_rad - Y) ** 2))

    inits = [
        numpy_helper.from_array(x_mean.astype(np.float32), name="obs_mean"),
        numpy_helper.from_array(x_inv_std.astype(np.float32), name="obs_inv_std"),
        numpy_helper.from_array(np.array(-10.0, dtype=np.float32), name="clip_lo"),
        numpy_helper.from_array(np.array(10.0, dtype=np.float32), name="clip_hi"),
        numpy_helper.from_array(w1.astype(np.float32), name="w1"),
        numpy_helper.from_array(b1.astype(np.float32), name="b1"),
        numpy_helper.from_array(w2.astype(np.float32), name="w2"),
        numpy_helper.from_array(b2.astype(np.float32), name="b2"),
        numpy_helper.from_array(w3.astype(np.float32), name="w3"),
        numpy_helper.from_array(b3.astype(np.float32), name="b3"),
        numpy_helper.from_array(y_scale.astype(np.float32), name="y_scale"),
        numpy_helper.from_array(y_mean.astype(np.float32), name="y_mean"),
    ]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["obs_c"]),
        helper.make_node("Mul", ["obs_c", "obs_inv_std"], ["obs_s"]),
        helper.make_node("Clip", ["obs_s", "clip_lo", "clip_hi"], ["obs_n"]),
        helper.make_node("MatMul", ["obs_n", "w1"], ["z1"]),
        helper.make_node("Add", ["z1", "b1"], ["z1b"]),
        helper.make_node("Tanh", ["z1b"], ["h1"]),
        helper.make_node("MatMul", ["h1", "w2"], ["z2"]),
        helper.make_node("Add", ["z2", "b2"], ["z2b"]),
        helper.make_node("Tanh", ["z2b"], ["h2"]),
        helper.make_node("MatMul", ["h2", "w3"], ["z3"]),
        helper.make_node("Add", ["z3", "b3"], ["z3b"]),
        helper.make_node("Tanh", ["z3b"], ["act_n"]),
        helper.make_node("Mul", ["act_n", "y_scale"], ["act_scaled"]),
        helper.make_node("Add", ["act_scaled", "y_mean"], ["action"]),
    ]
    graph = helper.make_graph(
        nodes,
        "openbiped_lerobot_bc_actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, act_dim])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    probe = sess.run(["action"], {"obs": X[:1].astype(np.float32)})[0]

    meta = {
        "source": "lerobot_bc",
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "samples": n_samples,
        "epochs": epochs,
        "train_mse_rad2": round(mse_rad2, 6),
        "onnx_sha256": sha256,
        "probe_finite": bool(np.all(np.isfinite(probe))),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"onnx_path": str(out_path), **meta}
