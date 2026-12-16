# OpenBiped (Series 3 — Autonomous Ego-Perception, Sim2Real RL & WebGL Studio)

**An Open-Source (MIT), Hardware-Agnostic Humanoid Robotics Stack — Built for Everyday Household Chores, AI-Assisted Control & Simulation-First Development**

[![Live 3D Demo](https://img.shields.io/badge/Live_3D_Simulator-robot.qvob.com-0ea5e9?style=for-the-badge)](https://robot.qvob.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8?style=for-the-badge)](pyproject.toml)

OpenBiped enables anyone—without owning physical robot hardware—to design, simulate, perceive, control, train via reinforcement learning, visualize in WebGL (`robot.qvob.com`), and command a **32-DoF bipedal household humanoid** (`~1.30 m`, `31.10 kg`, with `waist_pitch`, 6-DoF dexterous arms + wrists, 4-DoF parallel jaw grippers, and 2-DoF head camera) using lean, deterministic Python + MuJoCo + ONNX Runtime + MCP.

## Interactive 3D Simulation Showcase

Watch verified MuJoCo 500 Hz physics rollouts directly in your browser (zero GPU/X11 required):
- **Live Portal:** [https://robot.qvob.com](https://robot.qvob.com)
- **GitHub Pages Mirror:** [https://ozkantarik.github.io/openbiped](https://ozkantarik.github.io/openbiped)
- **Run Live Locally:** `openbiped studio --port 8765` (with interactive 25 N push recovery, scene randomization, ego-depth camera stream & household chore buttons)

## Architecture

```mermaid
flowchart TD
    LLM["AI Agent / Local LLM (MCP JSON-RPC stdio)"] --> HP["cognitive/household_planner.py + chore_registry.py + behavior_tree.py"]
    PERC["perception/camera.py (CPU mj_multiRay Depth) + scene_tracker.py"] --> HL["50 Hz Control: DCM Gait + SE2WaypointNavigator + ResidualONNXRunner"]
    RL["learning/residual_env.py (14-DoF) + vec_ppo.py -> export_residual_onnx"] --> HL
    HP --> HL
    HL --> CTRL["control/balance_controller.py + kinematics.py (32-DoF) + state_estimator.py"]
    CTRL --> SAFETY["hal/safety.py (Non-Bypassable Watchdog, Clamping, Thermal, E-Stop)"]
    SAFETY --> HAL["hal/interface.py (MuJoCoHAL / LinuxSocketCANHAL / ROS2Bridge)"]
    HAL --> SIM["sim/engine.py & household_env.py (500 Hz MuJoCo) / CAN-FD Hardware"]
    HAL --> STUDIO["viz/live_studio.py (HTTP+WebSocket Three.js WebGL Studio)"]
    SPEC["config/robot_spec.yaml (v0.3.0)"] --> GEN["description/generator.py + household_scene_gen.py + hardware/sizing.py"]
```

## Quickstart (`v0.3.0`)

```bash
git clone https://github.com/ozkantarik/openbiped.git
cd openbiped
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Verify environment, CPU ego-depth camera & 32-DoF MuJoCo model
openbiped doctor

# Launch interactive 3D WebGL Studio in your browser (zero GPU/X11 needed)
openbiped studio --port 8765

# Run a persistent zero-oracle household chore sequence
openbiped chore run tidy_kitchen

# Run full validation, linter, 27-test suite & Sim2Real Stress leaderboard
make verify-all
```

### Run the MCP Cognitive Bridge (for AI / LLM Clients)

```bash
openbiped mcp --studio --port 8765
```

Exposed MCP tools: `get_state`, `perceive_scene`, `stand`, `walk_velocity`, `point_hand`, `crouch`, `emergency_stop`, and **`run_household_chore`** (`pick_and_place_cup`, `wipe_table_surface`, `open_drawer`, `bimanual_carry_laundry`, `tidy_kitchen`, plus any user `@register_chore` plugin).

## Measured Verification Benchmarks (`Series 3 / v0.3.0`)

All numbers below are live-measured by `make verify-all` (`scripts/benchmark_all.py`) on headless MuJoCo 4.1.0 (`500 Hz` physics / `50 Hz` high-level) — also see [LEADERBOARD.md](LEADERBOARD.md):

| Suite / Metric | Measured Result | Gate Threshold |
| :--- | :--- | :--- |
| **Target Morphology** | 32 active DoF, 31.100 kg, 1.30 m class | Exact mass & floor-only contacts (`8`) |
| **Full Automated Test Suite (`pytest`)** | **27 / 27 PASSED** (`ruff check .` 0 errors) | Exit code 0, zero skips |
| **Analytical Leg IK Error (20 targets)** | Max `1.86e-7 m`, Mean `5.16e-8 m` | `< 1e-3 m` |
| **10s Standing + Sensor Noise + 25 N Pushes** | Min `pelvis_z = 0.7433 m`, Max tilt `1.84°` | `z > 85%` nominal, tilt `< 15°` |
| **5s Capture-Point (DCM) Walking** | Forward `0.970 m`, Min `z = 0.7221 m`, Max tilt `2.74°` | Stable forward steps, zero NaNs |
| **50 Hz ONNX Inference (32-DoF / 14-DoF Residual)** | Mean `0.113 ms` / `0.136 ms` (`2.50°` DR tilt) | `< 2.0 ms` |
| **Chore 1 — Ego-Depth Cup Pick & Place** | Lift `0.1142 m`, Tray `0.0908 m`, Grip `21.49 N` | Zero-oracle closed-loop contact |
| **Chore 2 — Countertop Surface Wiping** | Sponge displacement `0.0762 m` | Real tabletop sweep |
| **Chore 3 — Articulated Drawer Opening** | Drawer opened `0.1208 m` (`12.08 cm`) | Real T-bar pull >= `0.07 m` |
| **Chore 4 — Walk + Bimanual Laundry Lift** | Approach walk `0.1030 m`, Box lifted `0.0697 m` | Loco-manipulation lift >= `0.05 m` |
| **Persistent `tidy_kitchen` (Single World)** | `ok: True`, Max tilt `4.99°` | Cup + Wipe + Drawer continuous |
| **Sim2Real Stress (`DR + 4–6 ms CAN delay`)** | **`100.0%` (`6/6`)**, Perc Err `4.3 mm`, Tilt `3.02°` | `>= 85%` pass rate |

## Contribute Your Own Robot or Household Chore

- Add a new household skill in 15 lines using `@register_chore` (see [examples/chore_template.py](examples/chore_template.py) & [CONTRIBUTING.md](CONTRIBUTING.md)).
- Adapt OpenBiped to a custom humanoid morphology in 5 minutes ([docs/CUSTOM_HUMANOID_IN_5_MIN.md](docs/CUSTOM_HUMANOID_IN_5_MIN.md)).
- Pick up a starter task from [Good First Issues #9–#16](https://github.com/ozkantarik/openbiped/issues).

## Documentation

- [01 — Mechanical Design & BOM](docs/01_mechanical_and_bom.md)
- [02 — Dynamics, Estimation & Whole-Body Control](docs/02_dynamics_and_control.md)
- [03 — Sim-to-Real, HAL & Safety](docs/03_sim2real_and_safety.md)
- [04 — Series 2 Domestic Household Chores](docs/04_household_chores_series2.md)
- [Custom Humanoid in 5 Minutes](docs/CUSTOM_HUMANOID_IN_5_MIN.md)
- [ADR 0001 — Core Architecture Decisions](docs/adr/0001-architecture-decisions.md)
- [Power & Thermal Budget](hardware/power_budget.md)
- [ROS 2 / DDS Interface Mapping](hal/ros2_interfaces.md)

## License

MIT License — see [LICENSE](LICENSE).
