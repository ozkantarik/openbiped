"""Export trained PPO actor policy to ONNX with embedded metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from learning.ppo import PPOTrainer


def export_policy_to_onnx(trainer: PPOTrainer, out_path: Path) -> Path:
    """Export actor MLP + observation normalization directly into an ONNX graph."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = trainer.ac.params
    obs_dim = trainer.env.obs_dim
    act_dim = trainer.env.action_dim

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
        "openbiped_locomotion_actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, act_dim])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9

    # Residual envs (learning/residual_env.py) command only the locomotion
    # joints on top of the gait/balance baseline; describe that in metadata.
    residual_names = getattr(trainer.env, "residual_joint_names", None)
    residual_indices = getattr(trainer.env, "residual_joint_indices", None)
    is_residual = residual_names is not None and residual_indices is not None
    residual_cfg = getattr(trainer.env, "residual_cfg", None)
    meta: dict[str, Any] = {
        "robot": "openbiped",
        "policy_type": "residual" if is_residual else "full",
        "joint_order": list(residual_names) if is_residual else trainer.env.engine.joint_names,
        "full_joint_order": trainer.env.engine.joint_names,
        "default_q": (
            trainer.env.engine.default_q[list(residual_indices)].tolist()
            if is_residual
            else trainer.env.engine.default_q.tolist()
        ),
        "action_scale_rad": (
            float(residual_cfg.residual_scale_rad) if residual_cfg is not None else trainer.env.cfg.action_scale_rad
        ),
        "control_hz": int(round(1.0 / (trainer.env.engine.dt * trainer.env.engine.decimation))),
        "obs_dim": obs_dim,
        "act_dim": act_dim,
    }
    if is_residual:
        meta["residual_joint_names"] = list(residual_names)
        meta["residual_joint_indices"] = [int(i) for i in residual_indices]
        meta["baseline"] = "LIPM/DCM gait planner + whole-body balance controller"
        curriculum = getattr(trainer.env, "push_curriculum", None)
        if curriculum is not None:
            meta["push_curriculum"] = asdict(curriculum.cfg)
    for k, v in meta.items():
        prop = model.metadata_props.add()
        prop.key = k
        prop.value = json.dumps(v) if isinstance(v, (list, dict)) else str(v)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta["model_sha256"] = sha256
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_path
