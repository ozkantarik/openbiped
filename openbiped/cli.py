"""Unified CLI entrypoint (`openbiped doctor|validate|studio|chore|benchmark|mcp`)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from description.generator import DEFAULT_SPEC_PATH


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


def _cmd_validate(args: argparse.Namespace) -> int:
    from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, generate_all, load_spec
    from hardware.sizing import export_hardware_artifacts
    from scripts.validate_model import validate_all, validate_model

    spec_path = Path(args.config)
    if args.output is not None:
        out_root = Path(args.output)
    elif spec_path.resolve() == DEFAULT_SPEC_PATH.resolve():
        out_root = None
    else:
        out_root = REPO_ROOT / "build" / str(load_spec(spec_path)["robot"]["name"])

    generate_all(spec_path, out_root)
    if out_root is None:
        export_hardware_artifacts()
        validate_all()
    else:
        validate_model(spec_path, out_root)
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
    import control.household_tasks  # noqa: F401
    from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY
    from cognitive.household_planner import HouseholdPlanner

    if args.chore_action == "list":
        items = GLOBAL_CHORE_REGISTRY.catalog() + [{"name": "tidy_kitchen", "description": "Persistent multi-step cup + wipe + drawer sequence"}]
        print(json.dumps(items, indent=2))
        return 0
    if args.chore_action == "run":
        res = HouseholdPlanner().run_chore(args.name)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openbiped", description="OpenBiped Domestic Humanoid CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check Python, MuJoCo, ONNX, and CPU ego-depth camera readiness")
    p_validate = sub.add_parser("validate", help="Regenerate MJCF/URDF, BOM, and run validation checks")
    p_validate.add_argument(
        "--config",
        default=str(DEFAULT_SPEC_PATH),
        help="Path to a robot YAML spec (default: config/robot_spec.yaml)",
    )
    p_validate.add_argument(
        "--output",
        default=None,
        help="Directory for generated MJCF/URDF/manifest (default: in-repo build/<robot>)",
    )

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

    p_bm = sub.add_parser("benchmark", help="Run nominal + Sim2Real stress physics benchmarks")
    p_bm.add_argument("--quick", action="store_true", help="Fast CI smoke subset")

    p_mcp = sub.add_parser("mcp", help="Run JSON-RPC 2.0 MCP stdio server")
    p_mcp.add_argument("--studio", action="store_true", help="Attach LiveStudio WebGL server alongside MCP")
    p_mcp.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "studio":
        return _cmd_studio(args)
    if args.command == "chore":
        return _cmd_chore(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
