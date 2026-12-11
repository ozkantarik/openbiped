# OpenBiped (Series 2 — Domestic Household Edition)

**An Open-Source (MIT), Hardware-Agnostic Humanoid Robotics Stack — Built for Everyday Household Chores, AI-Assisted Control & Simulation-First Development**

OpenBiped enables anyone—without needing physical robot hardware—to design, simulate, control, train via reinforcement learning, and command a **32-DoF bipedal household humanoid** (`~1.30 m`, `31.10 kg`, with `waist_pitch`, 6-DoF dexterous arms + wrists, and 4-DoF parallel jaw grippers) using lean, deterministic Python + MuJoCo + ONNX Runtime + MCP.

## Architecture

```mermaid
flowchart TD
    LLM["AI Agent / Local LLM (MCP JSON-RPC stdio)"] --> HP["cognitive/household_planner.py + behavior_tree.py + skills.py"]
    HP --> HL["50 Hz High-Level Layer: LIPMGaitPlanner / ONNXPolicyRunner / HouseholdChoreExecutor"]
    RL["learning/ppo.py + env.py -> export_onnx.py"] --> HL
    HL --> CTRL["control/balance_controller.py + kinematics.py (32-DoF) + state_estimator.py"]
    CTRL --> SAFETY["hal/safety.py (Non-Bypassable Watchdog, Clamping, Thermal, E-Stop)"]
    SAFETY --> HAL["hal/interface.py (MuJoCoHAL / MockCANBusHAL / ROS2Bridge)"]
    HAL --> SIM["sim/engine.py & household_env.py (500 Hz MuJoCo) / CAN-FD Hardware"]
    SPEC["config/robot_spec.yaml (v0.2.0)"] --> GEN["description/generator.py + household_scene_gen.py + hardware/sizing.py"]
```

## Quickstart

```bash
git clone https://github.com/ozkantarik/openbiped.git
cd openbiped
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Generate & validate 32-DoF MJCF/URDF/Household Scene + BOM + Run full tests & benchmarks
make verify-all
```

### Run the MCP Cognitive Bridge (for AI / LLM Clients)

```bash
PYTHONPATH=. .venv/bin/python -m cognitive.mcp_server
```

Exposed MCP tools: `get_state`, `stand`, `walk_velocity`, `point_hand`, `crouch`, `emergency_stop`, **`run_household_chore`** (`pick_and_place_cup`, `wipe_table_surface`, `open_drawer`, `close_drawer`, `bimanual_carry_laundry`, `tidy_kitchen`).

## Measured Verification Benchmarks (`Series 2 / v0.2.0`)

All numbers below are live-measured by `make verify-all` (`scripts/benchmark_all.py`) on headless MuJoCo 4.1.0 (`500 Hz` physics / `50 Hz` high-level):

| Metric | Measured Result | Gate Threshold |
| :--- | :--- | :--- |
| **Target Morphology** | 32 active DoF, 31.100 kg, 1.30 m class | Exact mass & symmetry |
| **Analytical Leg IK Error (20 targets)** | Max `1.86e-7 m`, Mean `5.16e-8 m` | `< 1e-3 m` |
| **10s Standing + Sensor Noise + 25 N Pushes** | Min `pelvis_z = 0.7427 m`, Max tilt `1.91°` | `z > 85%` nominal, tilt `< 15°` |
| **5s Closed-Loop LIPM Walking** | Forward `0.591 m`, Min `z = 0.7194 m`, Max tilt `14.47°` | Stable forward steps, zero NaNs |
| **50 Hz ONNX Runtime Inference Latency (32 DoF)** | Mean `0.132 ms`, P95 `0.213 ms` | `< 2.0 ms` |
| **Chore 1 — Kitchen Cup Pick & Place** | Lift `0.102 m`, Tray transport `0.0847 m`, Grip `79.09 N` | Real contact lift & place |
| **Chore 2 — Countertop Surface Wiping** | Sponge displacement `0.0784 m`, Upright balance | Real tabletop sweep |
| **Chore 3 — Articulated Drawer Opening** | Drawer opened `0.1459 m` (`14.59 cm`), Max tilt `2.68°` | Real T-bar pull >= `0.07 m` |
| **Chore 3b — Articulated Drawer Closing** | Drawer `0.17 m → 0.0046 m`, Max tilt `1.97°`, zero self-collisions (also passes friction `0.65`/`1.30`) | Real palm push <= `0.02 m`, tilt < `10°` |
| **Chore 4 — Walk + Bimanual Laundry Lift** | Approach walk `0.1411 m`, Box lifted `0.080 m` | Loco-manipulation lift >= `0.05 m` |

## Documentation

- [01 — Mechanical Design & BOM](docs/01_mechanical_and_bom.md)
- [02 — Dynamics, Estimation & Whole-Body Control](docs/02_dynamics_and_control.md)
- [03 — Sim-to-Real, HAL & Safety](docs/03_sim2real_and_safety.md)
- [04 — Series 2 Domestic Household Chores](docs/04_household_chores_series2.md)
- [ADR 0001 — Core Architecture Decisions](docs/adr/0001-architecture-decisions.md)
- [Power & Thermal Budget](hardware/power_budget.md)
- [ROS 2 / DDS Interface Mapping](hal/ros2_interfaces.md)

## License

MIT License — see [LICENSE](LICENSE).
