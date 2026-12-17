"""Comprehensive tests for OpenBiped competitive upgrades (CAD/STEP, DIY BOM, Backlash, Squat-Walk, LeRobot, Studio Teleop, Local LLM, Eval)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cad.diy_actuator_cad import generate_diy_cycloidal_actuator_stls
from cad.step_exporter import export_editable_cad
from cad.stl_mesh import audit_stl_file
from cognitive.local_llm_adapter import LocalLLMAdapter, LocalLLMConfig
from cognitive.skills import CognitiveSkillExecutor
from description.generator import load_spec
from hardware.sizing import build_bom, export_hardware_artifacts
from learning.lerobot_bridge import LeRobotDatasetExporter, train_bc_and_export_onnx
from scripts.eval_harness import run_eval_suite
from sim.domain_rand import DomainRandConfig, DomainRandomizer
from sim.engine import MuJoCoEngine
from viz.live_studio import LiveStudioServer


def test_diy_cycloidal_stls_watertight_and_bed_bounds(tmp_path: Path) -> None:
    parts, plan_path = generate_diy_cycloidal_actuator_stls(out_dir=tmp_path)
    assert len(parts) == 4
    assert plan_path.exists()
    for p in parts:
        a = audit_stl_file(tmp_path / f"{p.part_id}.stl")
        assert a.watertight is True
        assert a.connected_components == 1
        assert a.fits_safe_envelope_210mm is True


def test_editable_step_and_scad_export(tmp_path: Path) -> None:
    step_p, scad_p = export_editable_cad(out_dir=tmp_path)
    step_txt = step_p.read_text(encoding="utf-8")
    scad_txt = scad_p.read_text(encoding="utf-8")
    assert "ISO-10303-21;" in step_txt
    assert "AUTOMOTIVE_DESIGN" in step_txt
    assert "END-ISO-10303-21;" in step_txt
    assert "module pelvis_half_assembly()" in scad_txt


def test_dual_tier_bom_budget_and_artifact_sync() -> None:
    spec = load_spec()
    diy_rows = build_bom(spec, tier="diy-cycloidal")
    pro_rows = build_bom(spec, tier="pro-qdd")
    diy_cost = sum(r["subtotal_cost_usd"] for r in diy_rows)
    pro_mass = sum(r["quantity"] * r["unit_mass_kg"] for r in pro_rows)
    assert diy_cost < 3500.0
    assert abs(pro_mass - 31.100) < 0.05
    csv_p, json_p, _ = export_hardware_artifacts()
    assert csv_p.exists() and json_p.exists()
    payload = json.loads(json_p.read_text(encoding="utf-8"))
    assert payload["diy_cycloidal_bom_cost_usd"] < 3500.0


def test_gear_backlash_sim2real_creates_deadzone_torque_difference() -> None:
    eng_clean = MuJoCoEngine(domain_randomizer=DomainRandomizer(DomainRandConfig(enabled=False), seed=0))
    eng_clean.reset()
    q_tgt = eng_clean.default_q.copy()
    q_tgt[3] += 0.004  # within 0.012 rad backlash deadzone
    dq_zero = np.zeros(eng_clean.nu)
    kp = np.full(eng_clean.nu, 100.0)
    kd = np.zeros(eng_clean.nu)
    t_ff = np.zeros(eng_clean.nu)

    obs_clean = eng_clean.step_pd(q_tgt, dq_zero, kp, kd, t_ff)

    dr = DomainRandConfig(
        enabled=True,
        friction_range=(1.0, 1.0),
        mass_scale_range=(1.0, 1.0),
        motor_strength_range=(1.0, 1.0),
        gyro_noise_std=0.0,
        acc_noise_std=0.0,
        encoder_pos_noise_std=0.0,
        encoder_vel_noise_std=0.0,
        delay_steps_range=(0, 0),
        backlash_range_rad=(0.012, 0.012),
    )
    eng_slop = MuJoCoEngine(domain_randomizer=DomainRandomizer(dr, seed=0))
    eng_slop.reset()
    obs_slop = eng_slop.step_pd(q_tgt, dq_zero, kp, kd, t_ff)
    assert abs(float(obs_clean.tau_applied[3])) > 0.25
    assert abs(float(obs_slop.tau_applied[3])) < abs(float(obs_clean.tau_applied[3])) * 0.1


def test_variable_height_squat_walk_and_arbiter_bounds() -> None:
    ex = CognitiveSkillExecutor()
    s = ex.hal.read_sensors()
    assert ex.arbiter.check_preconditions("walk_velocity", s, vx=0.10, pelvis_z_m=0.64).allowed
    assert not ex.arbiter.check_preconditions("walk_velocity", s, vx=0.10, pelvis_z_m=0.45).allowed

    res = ex.walk_velocity(vx=0.10, duration_s=0.8, pelvis_z_m=0.64)
    assert res["ok"] is True
    assert res["state"]["pelvis_z_m"] < 0.71


def test_lerobot_dataset_export_bc_onnx_and_studio_teleop(tmp_path: Path) -> None:
    ds_dir = tmp_path / "lerobot_ds"
    exp = LeRobotDatasetExporter(ds_dir)
    ep0 = exp.record_walk_demo(vx=0.12, pelvis_z_m=None, duration_s=0.6, include_depth=True)
    ep1 = exp.record_walk_demo(vx=0.10, pelvis_z_m=0.64, duration_s=0.6, include_depth=False)
    assert ep0 == 0 and ep1 == 1
    assert (ds_dir / "meta" / "info.json").exists()
    assert (ds_dir / "meta" / "episodes.jsonl").exists()
    assert (ds_dir / "meta" / "tasks.jsonl").exists()

    onnx_p = tmp_path / "bc_actor.onnx"
    summary = train_bc_and_export_onnx(ds_dir, onnx_p, epochs=25, seed=42)
    assert onnx_p.exists()
    assert summary["probe_finite"] is True
    assert summary["train_mse_rad2"] < 0.05

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, int(summary["obs_dim"])), dtype=np.float32)
    t0 = time.perf_counter()
    out = sess.run(["action"], {"obs": dummy})[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == (1, int(summary["act_dim"]))
    assert dt_ms < 5.0

    # Studio interactive teleop + LeRobot demo saving
    studio = LiveStudioServer(port=0)
    assert studio.handle_action("cmd_vel", {"vx": 0.12, "pelvis_z_m": 0.65})["ok"]
    assert studio.handle_action("record_demo", {"enabled": True, "task": "teleop_squat"})["recording"]
    for _ in range(5):
        pkt = studio.step_physics(n_steps=5)
        assert pkt["estopped"] is False
    saved = studio.handle_action("save_lerobot", {"out_dir": str(ds_dir)})
    assert saved["ok"] is True and saved["frames"] == 5


def test_local_llm_adapter_offline_and_mock_http() -> None:
    adapter = LocalLLMAdapter()
    r1 = adapter.dispatch("walk forward with squat height 0.65")
    assert r1["source"] == "deterministic_offline_parser"
    assert r1["tool"] == "walk_velocity"
    assert r1["result"]["ok"] is True

    class _MockLLMHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "stand",
                                        "arguments": json.dumps({"duration_s": 0.15}),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.handle_request, daemon=True)
    th.start()
    try:
        live_adapter = LocalLLMAdapter(cfg=LocalLLMConfig(endpoint=f"http://127.0.0.1:{port}/v1/chat/completions"))
        r2 = live_adapter.dispatch("please stand steady")
        assert r2["source"] == "local_llm_endpoint"
        assert r2["tool"] == "stand"
        assert r2["result"]["ok"] is True
    finally:
        srv.server_close()


def test_physical_ai_eval_harness_and_docker_files(tmp_path: Path) -> None:
    report = run_eval_suite(quick=True, out_path=tmp_path / "scorecard.json")
    assert report["all_passed"] is True
    assert report["score_pct"] == 100.0
    assert Path("Dockerfile").exists()
    assert Path("docker-compose.yml").exists()
