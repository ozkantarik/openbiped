# OpenBiped

**An Open-Source (MIT), Hardware-Agnostic Humanoid Robotics Stack — Built for AI-Assisted & Simulation-First Robotics**

OpenBiped enables anyone—even without physical robot hardware—to design, simulate, control, train via reinforcement learning, and command a full **23-DoF bipedal humanoid** (`~1.30 m`, `31.1 kg`) using lean, deterministic Python + MuJoCo + ONNX Runtime + MCP.

## Architecture

```mermaid
flowchart TD
    LLM["AI Agent / Local LLM (MCP JSON-RPC stdio)"] --> BT["cognitive/behavior_tree.py + skills.py"]
    BT --> HL["50 Hz High-Level Layer: LIPMGaitPlanner / ONNXPolicyRunner"]
    RL["learning/ppo.py + env.py -> export_onnx.py"] --> HL
    HL --> CTRL["control/balance_controller.py + kinematics.py + state_estimator.py"]
    CTRL --> SAFETY["hal/safety.py (Non-Bypassable Watchdog, Clamping, Thermal, E-Stop)"]
    SAFETY --> HAL["hal/interface.py (MuJoCoHAL / MockCANBusHAL / ROS2Bridge)"]
    HAL --> SIM["sim/engine.py (500 Hz MuJoCo Physics) / CAN-FD Hardware"]
    SPEC["config/robot_spec.yaml"] --> GEN["description/generator.py (MJCF + URDF) & hardware/sizing.py (BOM)"]
```

## Quickstart

```bash
git clone https://github.com/ozkantarik/openbiped.git
cd openbiped
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Generate & validate MJCF/URDF + BOM + Run full test & benchmark gate
make verify-all
```

### Run the MCP Cognitive Bridge (for AI / LLM Clients)

```bash
PYTHONPATH=. .venv/bin/python -m cognitive.mcp_server
```

Exposed MCP tools: `get_state`, `stand`, `walk_velocity`, `point_hand`, `crouch`, `emergency_stop`.

## Measured Verification Benchmarks

All numbers below are live-measured by `make benchmark` (`scripts/benchmark_all.py`) on headless MuJoCo 4.1.0 (`500 Hz` physics / `50 Hz` high-level):

| Metric | Measured Result | Gate Threshold |
| :--- | :--- | :--- |
| **Target Morphology** | 23 active DoF, 31.100 kg, 1.30 m class | Exact mass & symmetry |
| **Analytical Leg IK Error (20 targets)** | Max `1.36e-7 m`, Mean `5.09e-8 m` | `< 1e-3 m` |
| **10s Standing + Sensor Noise + 25 N Pushes** | Min `pelvis_z = 0.7419 m`, Max tilt `3.17°` | `z > 85%` nominal, tilt `< 15°` |
| **5s Closed-Loop LIPM Walking** | Forward `0.512 m`, Min `z = 0.7200 m`, Max tilt `7.21°` | Stable forward steps, zero NaNs |
| **50 Hz ONNX Runtime Inference Latency** | Mean `0.084 ms`, P95 `0.108 ms` | `< 2.0 ms` |

## Documentation

- [01 — Mechanical Design & BOM](docs/01_mechanical_and_bom.md)
- [02 — Dynamics, Estimation & Whole-Body Control](docs/02_dynamics_and_control.md)
- [03 — Sim-to-Real, HAL & Safety](docs/03_sim2real_and_safety.md)
- [ADR 0001 — Core Architecture Decisions](docs/adr/0001-architecture-decisions.md)
- [Power & Thermal Budget](hardware/power_budget.md)
- [ROS 2 / DDS Interface Mapping](hal/ros2_interfaces.md)

## Contributing with AI

See [AGENTS.md](AGENTS.md) and [WORK_BOARD.md](WORK_BOARD.md) for coordinate conventions, safety invariants, and verification gates (`make verify-all`).

## License

MIT License — see [LICENSE](LICENSE).
