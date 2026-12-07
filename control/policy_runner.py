"""Zero-dependency 50 Hz ONNX policy runner feeding the 500 Hz PD layer."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

from control.balance_controller import WholeBodyBalanceController
from control.kinematics import HumanoidKinematics
from sim.engine import MuJoCoEngine, SimObservation

ort.set_default_logger_severity(3)


class ONNXPolicyRunner:
    """Runs exported ONNX locomotion policies at 50 Hz with strict metadata validation."""

    def __init__(self, onnx_path: Path) -> None:
        self.onnx_path = onnx_path
        onnx_model = onnx.load(str(onnx_path))
        self.metadata: dict[str, Any] = {p.key: p.value for p in onnx_model.metadata_props}

        self.joint_order: list[str] = json.loads(self.metadata["joint_order"])
        self.default_q = np.array(json.loads(self.metadata["default_q"]), dtype=np.float64)
        self.action_scale = float(self.metadata["action_scale_rad"])
        self.control_hz = int(self.metadata["control_hz"])
        self.obs_dim = int(self.metadata["obs_dim"])
        self.act_dim = int(self.metadata["act_dim"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        self.kin = HumanoidKinematics()
        if self.joint_order != self.kin.joint_names:
            raise ValueError("ONNX joint_order metadata does not match config/robot_spec.yaml")
        self.prev_action = np.zeros(self.act_dim, dtype=np.float64)

    def build_obs(self, sim_obs: SimObservation, cmd: np.ndarray) -> np.ndarray:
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
                cmd,
                sim_obs.q - self.default_q,
                sim_obs.dq * 0.1,
                self.prev_action,
            ]
        ).astype(np.float32)

    def infer(self, obs_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        raw = self.session.run([self.output_name], {self.input_name: obs_vec[None, :]})[0][0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        act = np.clip(raw.astype(np.float64), -1.0, 1.0)
        q_des = np.clip(self.default_q + self.action_scale * act, self.kin.q_min, self.kin.q_max)
        self.prev_action = act
        return q_des, act, dt_ms

    def run_sim_rollout(self, duration_s: float = 5.0, cmd: tuple[float, float, float] = (0.2, 0.0, 0.0)) -> dict[str, Any]:
        engine = MuJoCoEngine()
        balance = WholeBodyBalanceController(self.kin)
        sim_obs = engine.reset(keyframe="stand")
        self.prev_action.fill(0.0)
        cmd_arr = np.asarray(cmd, dtype=np.float64)

        total_hl_steps = int(round(duration_s * self.control_hz))
        latencies_ms: list[float] = []
        min_z = float(sim_obs.pelvis_pos[2])

        for _ in range(total_hl_steps):
            obs_vec = self.build_obs(sim_obs, cmd_arr)
            q_des, _, lat_ms = self.infer(obs_vec)
            latencies_ms.append(lat_ms)
            for _ in range(engine.decimation):
                t_ff = balance.compute_gravity_feedforward(engine.data.qpos[7 : 7 + engine.nu], 0.5, 0.5)
                sim_obs = engine.step_pd(q_des, t_ff=t_ff)
                if np.any(np.isnan(sim_obs.q)):
                    raise RuntimeError("NaN detected during ONNX Sim2Sim rollout")
                min_z = min(min_z, float(sim_obs.pelvis_pos[2]))

        return {
            "duration_s": duration_s,
            "steps": total_hl_steps,
            "final_pelvis_z": float(sim_obs.pelvis_pos[2]),
            "min_pelvis_z": min_z,
            "mean_inference_ms": float(np.mean(latencies_ms)),
            "p95_inference_ms": float(np.percentile(latencies_ms, 95)),
        }
