# OpenBiped (Series 3 — Autonomous Ego-Perception, Sim2Real RL & WebGL Studio)

**An Open-Source (MIT), Hardware-Agnostic Humanoid Robotics Stack — Built for Everyday Household Chores, AI-Assisted Control & Simulation-First Development**

[![1-Click 3D WebGL (GitHub Pages)](https://img.shields.io/badge/1--Click_3D_Simulator-GitHub_Pages-0ea5e9?style=for-the-badge)](https://ozkantarik.github.io/openbiped/)
[![Open In Colab](https://img.shields.io/badge/Run_Live_Sim-Google_Colab-f97316?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ozkantarik/openbiped/blob/main/notebooks/openbiped_live_sim.ipynb)
[![Open in GitHub Codespaces](https://img.shields.io/badge/Dev_In_Browser-Codespaces-6366f1?style=for-the-badge&logo=github)](https://codespaces.new/ozkantarik/openbiped)
[![Live Portal](https://img.shields.io/badge/Portal-robot.qvob.com-14b8a6?style=for-the-badge)](https://robot.qvob.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8?style=for-the-badge)](pyproject.toml)

OpenBiped enables anyone—without owning physical robot hardware—to simulate, perceive, control, train via reinforcement learning, inspect in browser WebGL, and command via MCP a **32-DoF bipedal household humanoid** (`~1.30 m`, `31.10 kg`, `waist_pitch`, 6-DoF dexterous arms + wrists, 4-DoF parallel jaw grippers, and 2-DoF head camera) using lean, deterministic Python + MuJoCo + ONNX Runtime.

## Watch 500 Hz MuJoCo Simulations in 1 Click (No Custom Domain or Install Required)

Visitors on GitHub can inspect verified **500 Hz MuJoCo rigid-body physics** immediately—right here in the README or with one click in your browser:

| **Tidy Kitchen (Zero-Oracle Ego-Depth)** | **Wash, Spin & Hang Laundry** | **Closed-Loop Steam Ironing** |
| :---: | :---: | :---: |
| ![Tidy Kitchen](docs/media/tidy_kitchen.gif) | ![Wash & Hang](docs/media/wash_and_hang.gif) | ![Steam Ironing](docs/media/iron_garment.gif) |
| **Fold & Store Behind Wardrobe Door** | **DCM Walk + 15 N Push Recovery** | **1-Click Interactive Browser WebGL** |
| ![Fold & Wardrobe](docs/media/fold_and_store.gif) | ![DCM Walk + Push](docs/media/dcm_walk_push.gif) | [**Launch Interactive 3D Studio**](https://ozkantarik.github.io/openbiped/) |

- **1-Click GitHub Pages 3D Studio (No Custom Domain Needed):** [https://ozkantarik.github.io/openbiped/](https://ozkantarik.github.io/openbiped/) — interactive Three.js playback of all 8 verified rollouts (wash/hang, iron, fold/wardrobe, spatial memory fetch, kitchen tidy, bimanual carry, DCM walk, 25 N push recovery).
- **1-Click Cloud Python / MuJoCo Notebook:** [Open in Google Colab](https://colab.research.google.com/github/ozkantarik/openbiped/blob/main/notebooks/openbiped_live_sim.ipynb) or [Open in GitHub Codespaces](https://codespaces.new/ozkantarik/openbiped).
- **Hosted Community Portal:** [https://robot.qvob.com](https://robot.qvob.com)
- **Local Real-Time Interactive Server:** `openbiped studio --port 8765` (with live 25 N push injection, domain randomization, ego-depth stream & household preset buttons).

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

# Run a household chore preset, Physical AI scorecard, LeRobot pipeline, or validation suite
openbiped chore run wash_and_hang_laundry
openbiped eval
openbiped lerobot --episodes 2 --train-onnx
openbiped bom --tier diy-cycloidal

# Run full validation, linter, 43-test suite & Sim2Real Stress leaderboard
make verify-all
```

### Run the MCP Cognitive Bridge (for AI / LLM Clients)

```bash
openbiped mcp --studio --port 8765
```

Exposed MCP tools: `get_state`, `perceive_scene`, `query_spatial_memory`, `stand`, `walk_velocity`, `point_hand`, `crouch`, `emergency_stop`, and **`run_household_chore`** (`wash_and_hang_laundry`, `iron_garment`, `fold_and_store_wardrobe`, `fetch_remembered_item`, `pick_and_place_cup`, `wipe_table_surface`, `open_drawer`, `bimanual_carry_laundry`, `tidy_kitchen`, `tidy_and_memorize`, plus any `@register_chore` plugin).

## Measured Verification Benchmarks (`Series 3 / v0.3.0`)

All numbers below are live-measured by `make verify-all` (`pytest` + `scripts/benchmark_all.py`) and replay exports on headless MuJoCo (`500 Hz` physics / `50 Hz` high-level) — also see [LEADERBOARD.md](LEADERBOARD.md):

| Suite / Metric | Measured Result | Gate Threshold |
| :--- | :--- | :--- |
| **Target Morphology** | 32 active DoF, 31.100 kg, 1.30 m class | Exact mass & floor-only contacts (`8`) |
| **Full Automated Test Suite (`pytest`)** | **43 / 43 PASSED** (`ruff check .` 0 errors) | Exit code 0, zero skips |
| **Physical AI Eval (`openbiped eval`)** | **100.0% (4/4)**: `5.2 mm` cup perc, `0.706°` 25N push, `2.959°` squat+backlash walk, MCP safe | `all_passed == True` |
| **Analytical Leg IK Error (20 targets)** | Max `1.86e-7 m`, Mean `5.16e-8 m` | `< 1e-3 m` |
| **10s Standing + Sensor Noise + 25 N Pushes** | Min `pelvis_z = 0.7433 m`, Max tilt `1.84°` | `z > 85%` nominal, tilt `< 15°` |
| **5s Capture-Point (DCM) Walking** | Forward `0.970 m`, Min `z = 0.7221 m`, Max tilt `2.74°` | Stable forward steps, zero NaNs |
| **50 Hz ONNX Inference (32-DoF / 14-DoF Residual)** | Mean `0.149 ms` (`P95 0.233 ms`) / `0.114 ms` (`2.50°` DR tilt) | `< 2.0 ms` |
| **Kitchen Suite (Cup / Wipe / Drawer / Bimanual)** | Cup `0.1142 m` (`21.49 N`), Wipe `0.0762 m`, Drawer `0.1208 m`, Walk+Lift `0.0697 m` | Zero-oracle continuous contacts |
| **Persistent `tidy_kitchen` (Single World)** | `ok: True`, Max tilt `4.99°` | Cup + Wipe + Drawer continuous |
| **Sim2Real Stress (`DR + 4–6 ms CAN delay`)** | **`100.0%` (`6/6`)**, Perc Err `4.3 mm`, Tilt `3.02°` | `>= 85%` pass rate |
| **Preset — `wash_and_hang_laundry`** | Door `0.90 rad`, Drum `8.5 rad`, Rack `0.9868 m`, Tilt `2.07°` | Load, spin & hang >= `0.945 m` |
| **Preset — `iron_garment`** | Grip `5.68 N`, Stroke `0.1404 m`, Parked `0.766 m`, Tilt `1.79°` | Grasp, press & park cleanly |
| **Preset — `fold_and_store_wardrobe`** | Door `1.149 rad`, Stored `[0.4658, -0.252] m`, Memory `2`, Tilt `2.69°` | Store inside closet & close door |
| **Preset — `fetch_remembered_item`** | `"gömlek"` `0.2224 m` (`z=0.9474 m`, `1.92°`), `"eşya"` `0.2171 m` (`z=0.9498 m`, `1.61°`) | SpatialMemory query + delivery >= `0.12 m` |

## Contribute Your Own Robot or Household Chore

- Add a new household skill in ~35 lines using `@register_chore` (see [examples/chore_template.py](examples/chore_template.py) & [CONTRIBUTING.md](CONTRIBUTING.md)).
- Adapt OpenBiped to a custom humanoid morphology in 5 minutes ([docs/CUSTOM_HUMANOID_IN_5_MIN.md](docs/CUSTOM_HUMANOID_IN_5_MIN.md)).
- Pick up a starter task from [Good First Issues #9–#16](https://github.com/ozkantarik/openbiped/issues).

## Home 3D Printing, Extension Modules & Cloud Mini-PC

- **Home 3D-Printable Chassis (`cad/`, `openbiped cad`):** **19 watertight 1-component structural STLs** (`<=210mm` home FDM bed, `5.89 kg` filament) **+ 4 DIY Cycloidal Actuator STLs** (`OB-CYC-8308` 10:1 & `OB-CYC-5010` 8:1), editable ISO AP214 **`.step` kinematic envelope + `.scad` parametric CAD**, and dual BOM tiers via `openbiped bom --tier diy-cycloidal` (**`$2,842`**, `27.49 kg`, indoor `<= 0.18 m/s` tier) vs `pro-qdd` (**`$8,269`**, `31.10 kg`). See [05 — Home 3D Printing & Build Plan](docs/05_manufacturing_and_3d_printing.md) & [07 — Competitive Benchmark & Architecture Moat](docs/07_competitive_benchmark_and_roadmap.md).
- **`OB-QR-54` Extension Modules (`cad/extensions_cad.py`, `control/extension_chores.py`):** Conical `60°` poka-yoke wrist dovetail with `8 mm` rear backstop + `XT30PB(2+2)` `12V` SELV (`<= 6A` eFuse) + `STM32G0B1` Tool-Tag PCB + `Ø50 mm` forearm load-bypass collar with **5 printable STL toolheads** (`kitchen_utensil`, `kitchen_pan_hook`, `rotary_scrubber`, `forearm_tank_collar`, `utility_caddy`) and closed-loop skills (`prepare_meal_utensil`, zero-oracle `scrub_and_squeegee_clean`, `carry_utility_caddy`) — see [06 — Extension Modules & Mini-PC Cloud Gateway](docs/06_extensions_and_cloud_minipc.md).
- **Safety-Isolated Cloud AI Gateway (`openbiped cloud`, `cognitive/cloud_bridge.py`):** Layer-2 HTTP/HMAC/anti-replay gateway (`±5 s` replay cache, Bearer auth, non-blocking E-stop preemption & `50 ms` dead-man watchdog) isolating remote Cloud LLM/VLM planners from `500 Hz` RT safety loops (`<= 1.5 s` lease TTL).
- **LeRobot Bridge, Local Edge LLM & Docker (`openbiped lerobot`, `Dockerfile`):** Export MuJoCo/Studio teleop demonstrations to LeRobot v2 manifests (`episodes.jsonl` + phase/command-conditioned `.npz` chunks), train pure-NumPy Behavioral Cloning to verified ONNX in seconds, run offline/Ollama/Gemma local LLMs safely through `LocalLLMAdapter -> OpenBipedMCPServer`, or spin up headless Studio + Cloud Gateway with `docker compose up --build`.
- **Perception Scope Transparency:** Kitchen `tidy_kitchen` and `scrub_and_squeegee_clean` run strictly zero-oracle `EgocentricDepthCamera` perception; `fetch_remembered_item` queries episodic `SpatialMemory`; `wash_and_hang_laundry` captures live non-mutating `mj_multiRay` depth verification alongside articulated MuJoCo fixture kinematics ([04 — Series 2 & Laundry/Wardrobe Chores](docs/04_household_chores_series2.md)).

## Documentation

- [01 — Mechanical Design & BOM](docs/01_mechanical_and_bom.md)
- [02 — Dynamics, Estimation & Whole-Body Control](docs/02_dynamics_and_control.md)
- [03 — Sim-to-Real, HAL & Safety](docs/03_sim2real_and_safety.md)
- [04 — Series 2 & Laundry/Wardrobe Chores](docs/04_household_chores_series2.md)
- [05 — Home 3D Printing & Hybrid Build Plan](docs/05_manufacturing_and_3d_printing.md)
- [06 — Extension Modules (`OB-QR-54`) & Cloud Mini-PC](docs/06_extensions_and_cloud_minipc.md)
- [07 — Competitive Benchmark & Architecture Moat](docs/07_competitive_benchmark_and_roadmap.md)
- [Custom Humanoid in 5 Minutes](docs/CUSTOM_HUMANOID_IN_5_MIN.md)
- [ADR 0001 — Core Architecture Decisions](docs/adr/0001-architecture-decisions.md)
- [Power & Thermal Budget](hardware/power_budget.md)
- [ROS 2 / DDS Interface Mapping](hal/ros2_interfaces.md)

## License

MIT License — see [LICENSE](LICENSE).
