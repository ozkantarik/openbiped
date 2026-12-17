"""Unified CLI entrypoint (`openbiped doctor|validate|studio|chore|benchmark|mcp`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


def _cmd_doctor() -> int:
    import mujoco
    import numpy as np
    import onnxruntime as ort

    from perception.camera import EgocentricDepthCamera
    from sim.household_env import HouseholdSimEnv

    print(f"OpenBiped Doctor | Python {sys.version.split()[0]} | MuJoCo {mujoco.__version__} | ONNXRuntime {ort.__version__}")
    env = HouseholdSimEnv()
    # Aim head down toward counter so doctor measures realistic ray hits on tabletop & objects
    neck_p_idx = env.engine.joint_names.index("neck_pitch")
    env.engine.data.qpos[7 + neck_p_idx] = 0.56
    mujoco.mj_forward(env.engine.model, env.engine.data)
    cam = EgocentricDepthCamera(env.engine.model)
    t0 = time.perf_counter()
    df = cam.capture(env.engine.data, add_noise=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    hits = int(np.sum(df.depth_m > 0.0))
    print(f"Scene: {env.scene_path.name} | DoF={env.engine.nu} | EgoDepth={df.width}x{df.height} ({hits} hits in {dt_ms:.2f} ms)")
    print("Status: READY (zero GPU/X11 required)")
    return 0


def _cmd_validate() -> int:
    from description.generator import generate_all
    from hardware.sizing import export_hardware_artifacts
    from scripts.validate_model import validate_all

    generate_all()
    export_hardware_artifacts()
    validate_all()
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from viz.live_studio import LiveStudioServer, export_replay_json

    if args.export_replay is not None:
        out = export_replay_json(Path(args.export_replay), chore=args.chore)
        print(f"Exported static Three.js replay JSON -> {out}")
        return 0
    LiveStudioServer(host=args.host, port=args.port).serve_forever()
    return 0


def _cmd_chore(args: argparse.Namespace) -> int:
    # Ensure built-in chores are registered
    import control.extension_chores  # noqa: F401
    import control.household_tasks  # noqa: F401
    import control.laundry_wardrobe_tasks  # noqa: F401
    from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY
    from cognitive.household_planner import HouseholdPlanner

    if args.chore_action == "list":
        items = GLOBAL_CHORE_REGISTRY.catalog() + [
            {"name": "tidy_kitchen", "description": "Persistent multi-step cup + wipe + drawer sequence"},
            {"name": "tidy_and_memorize", "description": "Continuous wash, iron, fold & wardrobe store + spatial-memory fetch"},
        ]
        print(json.dumps(items, indent=2))
        return 0
    if args.chore_action == "run":
        res = HouseholdPlanner().run_chore(args.name, item=args.item)
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    return 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from scripts.benchmark_all import run_benchmarks

    run_benchmarks(quick=args.quick)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from cognitive.mcp_server import OpenBipedMCPServer

    if args.studio:
        import threading

        from viz.live_studio import LiveStudioServer

        studio = LiveStudioServer(host="127.0.0.1", port=args.port)
        # Share the studio's unified HAL & ChoreExecutor with MCP!
        srv = OpenBipedMCPServer()
        srv.executor.hal = studio.hal
        srv.chore_executor = studio.chore_exec
        srv.household.executor = studio.chore_exec
        threading.Thread(target=studio.serve_forever, daemon=True).start()
        print(f"[openbiped-mcp] LiveStudio attached at http://127.0.0.1:{args.port}", file=sys.stderr, flush=True)
        srv.serve_stdio()
        return 0
    OpenBipedMCPServer().serve_stdio()
    return 0


def _cmd_cad() -> int:
    from cad.diy_actuator_cad import generate_diy_cycloidal_actuator_stls
    from cad.extensions_cad import generate_extension_stl_parts
    from cad.humanoid_cad import generate_humanoid_stl_parts
    from cad.step_exporter import export_editable_cad

    h_parts, h_plan = generate_humanoid_stl_parts()
    e_parts, e_plan = generate_extension_stl_parts()
    d_parts, d_plan = generate_diy_cycloidal_actuator_stls()
    step_p, scad_p = export_editable_cad()
    print(f"Humanoid 3D-printable STLs: {len(h_parts)} unique parts -> {h_plan}")
    print(f"Extension module STLs:      {len(e_parts)} unique parts -> {e_plan}")
    print(f"DIY Cycloidal Actuator STLs:{len(d_parts)} unique parts -> {d_plan}")
    print(f"Editable Parametric CAD:    {step_p} & {scad_p}")
    return 0


def _cmd_bom(args: argparse.Namespace) -> int:
    from description.generator import load_spec
    from hardware.sizing import build_bom

    spec = load_spec()
    rows = build_bom(spec, tier=args.tier)
    total_usd = round(sum(r["subtotal_cost_usd"] for r in rows), 2)
    total_kg = round(sum(r["quantity"] * r["unit_mass_kg"] for r in rows), 3)
    print(json.dumps({"tier": args.tier, "line_items": len(rows), "total_mass_kg": total_kg, "total_cost_usd": total_usd}, indent=2))
    return 0


def _cmd_lerobot(args: argparse.Namespace) -> int:
    from learning.lerobot_bridge import LeRobotDatasetExporter, train_bc_and_export_onnx

    exp = LeRobotDatasetExporter(args.out)
    eps = []
    for i in range(args.episodes):
        pz = 0.64 if (i % 2 == 1) else None
        ep_idx = exp.record_walk_demo(vx=0.14, pelvis_z_m=pz, duration_s=1.2)
        eps.append(ep_idx)
    res: dict[str, Any] = {"dataset_dir": str(args.out), "recorded_episodes": eps}
    if args.train_onnx:
        res["bc_onnx"] = train_bc_and_export_onnx(args.out, args.onnx_out, epochs=args.epochs)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from scripts.eval_harness import run_eval_suite

    report = run_eval_suite(quick=not args.full, out_path=args.out)
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


def _cmd_cloud(args: argparse.Namespace) -> int:
    from cognitive.cloud_bridge import CloudAIGateway, MiniPCNodeConfig

    cfg = MiniPCNodeConfig(bind_host=args.host, bind_port=args.port, cloud_endpoint=args.cloud_url)
    gw = CloudAIGateway(config=cfg)
    if args.dry_run:
        tel = gw.build_uplink_telemetry()
        res = gw.handle_cloud_command({"id": 1, "tool": "stand", "arguments": {"duration_s": 0.2}, "lease_ttl_s": 1.0})
        print(json.dumps({"ok": bool(res.get("ok")), "node": cfg.node_id, "can_buses": list(cfg.can_buses), "telemetry_keys": list(tel.keys()), "lease_test": res}, indent=2))
        return 0 if res.get("ok") else 1
    gw.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openbiped", description="OpenBiped Domestic Humanoid CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, MuJoCo, ONNX, and CPU ego-depth camera readiness")
    sub.add_parser("validate", help="Regenerate MJCF/URDF, BOM, and run validation checks")

    p_studio = sub.add_parser("studio", help="Launch zero-GPU Three.js WebGL studio or export static replay")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    p_studio.add_argument("--export-replay", type=Path, default=None)
    p_studio.add_argument("--chore", default="tidy_kitchen")

    p_chore = sub.add_parser("chore", help="List or execute registered household chores")
    chore_sub = p_chore.add_subparsers(dest="chore_action", required=True)
    chore_sub.add_parser("list", help="List built-in and plugin household chores")
    p_crun = chore_sub.add_parser("run", help="Run a registered household chore")
    p_crun.add_argument("name", help="Chore name")
    p_crun.add_argument("--item", default=None, help="Target item/clothing query for fetch_remembered_item")

    p_bm = sub.add_parser("benchmark", help="Run nominal + Sim2Real stress physics benchmarks")
    p_bm.add_argument("--quick", action="store_true", help="Fast CI smoke subset")

    p_mcp = sub.add_parser("mcp", help="Run JSON-RPC 2.0 MCP stdio server")
    p_mcp.add_argument("--studio", action="store_true", help="Attach LiveStudio WebGL server alongside MCP")
    p_mcp.add_argument("--port", type=int, default=8765)

    sub.add_parser("cad", help="Export watertight <=210mm STL, DIY cycloidal actuator STLs & editable STEP/SCAD CAD")

    p_bom = sub.add_parser("bom", help="Print BOM summary for commercial QDD ('pro-qdd') or DIY <$3.5k ('diy-cycloidal')")
    p_bom.add_argument("--tier", choices=["pro-qdd", "diy-cycloidal"], default="pro-qdd")

    p_lr = sub.add_parser("lerobot", help="Export LeRobot v2 episodes from MuJoCo and optionally train BC->ONNX")
    p_lr.add_argument("--out", type=Path, default=Path("artifacts/lerobot_dataset"))
    p_lr.add_argument("--episodes", type=int, default=2)
    p_lr.add_argument("--train-onnx", action="store_true")
    p_lr.add_argument("--onnx-out", type=Path, default=Path("artifacts/lerobot_bc_policy.onnx"))
    p_lr.add_argument("--epochs", type=int, default=25)

    p_eval = sub.add_parser("eval", help="Run Physical AI verification scorecard across perception, push, squat+backlash, and MCP")
    p_eval.add_argument("--full", action="store_true")
    p_eval.add_argument("--out", type=Path, default=Path("artifacts/eval_scorecard.json"))

    p_cloud = sub.add_parser("cloud", help="Run Layer-2 onboard Mini-PC Cloud AI gateway")
    p_cloud.add_argument("--host", default="127.0.0.1")
    p_cloud.add_argument("--port", type=int, default=8770)
    p_cloud.add_argument("--cloud-url", default="wss://api.openbiped.cloud/v1/robot-uplink")
    p_cloud.add_argument("--dry-run", action="store_true", help="Verify telemetry & bounded lease handling offline")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "validate":
        return _cmd_validate()
    if args.command == "studio":
        return _cmd_studio(args)
    if args.command == "chore":
        return _cmd_chore(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    if args.command == "cad":
        return _cmd_cad()
    if args.command == "bom":
        return _cmd_bom(args)
    if args.command == "lerobot":
        return _cmd_lerobot(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "cloud":
        return _cmd_cloud(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
