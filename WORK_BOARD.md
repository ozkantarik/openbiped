# OpenBiped Living Work Board

Tracks execution phases, Series 2 & Series 3 upgrades, task statuses (`[PENDING]`, `[IN_PROGRESS]`, `[VERIFIED]`, `[BLOCKED]`), root-cause diagnostics, and measured verification metrics.

## Phase Status Overview

| Phase | Scope | Status | Gate Result |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Environment Bootstrap & Governance | `[VERIFIED]` | Gate 0 passed (`pytest` 2/2, `ruff` clean, commit `7fdddb0`) |
| **Phase 1** | Parametric Mechanical Design, BOM & Description | `[VERIFIED]` | Passed: 31.100 kg, 32 DoF, 0 warnings, 8 floor-only contacts |
| **Phase 2** | Headless Simulation & Telemetry Engine | `[VERIFIED]` | Gate 2 passed (5s drop test upright, GRF ~305 N, PNG/NPZ/JSONL telemetry) |
| **Phase 3** | Kinematics, State Estimation & Whole-Body Control | `[VERIFIED]` | Gate 3 passed (IK `1.86e-7 m`, 10s noisy stand + 25N pushes `1.84°`, 5s walk `0.970 m`) |
| **Phase 4** | RL Environment, PPO & ONNX Sim2Sim Pipeline | `[VERIFIED]` | Gate 4 passed (`0.113 ms` 32-DoF ONNX & `0.136 ms` 14-DoF Residual ONNX `2.50°` DR tilt) |
| **Phase 5** | HAL, CAN-FD, SocketCAN, Safety Supervisor & ROS 2 Bridge | `[VERIFIED]` | Gate 5 passed (CAN-FD MIT 8-byte roundtrip, Linux SocketCAN loopback, 20ms watchdog, E-stop latch) |
| **Phase 6** | Cognitive Skills, Behavior Tree, Chore SDK & MCP Server | `[VERIFIED]` | Gate 6 passed (JSON-RPC stdio MCP, `perceive_scene`, `@register_chore` plugin discovery, safety rejection) |
| **Phase 7** | Engineering Handbook, Master CI Gate & Web Deployment | `[VERIFIED]` | Gate 7 passed (`make verify-all` **31/31** green, GitHub Pages & `robot.qvob.com` live) |
| **Series 2** | Domestic Household Design & 4 Chore Simulations | `[VERIFIED]` | All 4 chores (`cup`, `wipe`, `drawer`, `bimanual`) passed real MuJoCo contact physics |
| **Series 3** | Ego-Depth, DCM/SE(2), Residual PPO, Three.js Studio, Laundry/Iron/Wardrobe & Spatial Memory | `[VERIFIED]` | `tidy_kitchen` (`4.99°`), `Sim2Real Stress` **100% (6/6)**, `wash/iron/fold/fetch` **5/5 PASSED** |

| **Manufacturing & Extensions** | Home `<=210mm` STL Chassis + `OB-QR-54` Kitchen/Clean/Caddy + Layer-2 Cloud Mini-PC | `[VERIFIED]` | `19` humanoid + `5` extension 1-comp watertight STLs (`5.89 kg` BOM-matched), `3/3` extension chores + fail-closed/anti-replay Cloud gateway verified |
| **OSS Competitive Edge** | DIY Cycloidal CAD & `$2,842` BOM + `.step`/`.scad` + Backlash DR + Squat-Walk + LeRobot BC-ONNX + `openbiped eval` + Local LLM + Docker | `[VERIFIED]` | `4/4` cycloidal STLs, `90 KB` AP214 `.step`, `openbiped eval` **100% (4/4)**, Carbon audit **PASS**, **`43/43 pytest`** (`ruff` 0 errors) |

## Measured Verification Metrics (`Series 3 / v0.3.0`)
- **Target DoF:** 32 active DoF (12 leg + 2 torso yaw/pitch + 12 arm w/ wrists + 4 parallel grippers + 2 head), 31.100 kg
- **Physics Timestep / Control Rates:** 500 Hz physics (2 ms) / 50 Hz high-level
- **IK Position Error:** Max `1.86e-7 m`, Mean `5.16e-8 m` (20 random reachable targets)
- **Standing Balance Duration:** `10.0 s` under IMU/encoder noise (`min_z = 0.7433 m`)
- **Push Recovery Impulse:** Survived `2.5 N·s` (`25 N x 0.1 s`) lateral & frontal torso pushes (`max_tilt = 1.84°`)
- **Capture-Point (DCM) Walking (5.0 s):** `0.970 m` forward travel (`min_z = 0.7221 m`, `max_tilt = 2.74°`)
- **ONNX Inference Latency:** 32-DoF `0.149 ms` (P95 `0.233 ms`) / 14-DoF Residual `0.114 ms` (`2.50°` DR tilt)
- **Household Chores:** Cup lift `0.1142 m` / tray `0.0908 m` (`21.49 N` grip), Wipe `0.0762 m`, Drawer `0.1208 m`, Walk+Bimanual `0.1030 m` walk / `0.0697 m` lift
- **Extended Presets & Spatial Memory:** `wash_and_hang_laundry` (`rack_z=0.9868 m`, `2.07°`), `iron_garment` (`5.68 N`, `0.1404 m`, `1.79°`), `fold_and_store_wardrobe` (`door=1.149 rad`, `stored=[0.4658, -0.252]`, `2.69°`), `fetch_remembered_item` (`gömlek` `0.2224 m`, `1.92°`; `eşya` `0.2171 m`, `1.61°`)
- **Persistent `tidy_kitchen` (Zero-Oracle Single World):** `ok=True`, max tilt `4.99°`
- **Sim2Real Stress (`DR + 4–6 ms CAN delay`, 3 seeds):** `100.0%` (`6/6`), mean ego-depth err `0.0043 m` (`4.3 mm`), max tilt `3.02°`
- **Total Passing Tests:** `43 passed` across 16 test modules (`ruff check .` 0 errors)
- **Physical AI Eval Harness (`openbiped eval`):** `100.0%` (`4/4` in `9.58 s`: cup `5.2 mm` perc err, `0.706°` 25 N push, `2.959°` squat-walk w/ `0.441°` backlash + `0.0507 m` advance, MCP unsafe rejection)
- **BOM Tiers:** `diy-cycloidal` (`$2,842.00`, `41` items, `27.487 kg`) & `pro-qdd` (`$8,269.00`, `49` items, `31.100 kg`)

## Diagnostic & Root-Cause Log (`Series 2 & Series 3`)
- **Phase 2/3 Standing Pitch Sag:** Fixed via Jacobian-transpose leg support feedforward and foot-offset centering.
- **Phase 3 Estimator & Roll Sign Verification:** Verified `acc_roll = atan2(-ay, az)` on MuJoCo proper-acceleration accelerometer, added stance-foot anchor XY odometry for drift-free manipulation.
- **Series 3 Ego-Depth & Collision Mask Fixes:**
  1. Replaced non-colliding `drawer_box` with 5-plate physical drawer tray (`contype=16, conaffinity=8`), set robot limb/pelvis masks (`contype=5, conaffinity=13`) so torso/forearm collide cleanly with household objects while arms can cross torso without self-lock.
  2. Unified single `HouseholdSimEnv` + `MuJoCoHAL` (`SafetySupervisor`) across `MCP`, `HouseholdPlanner`, and `LiveStudioServer` (eliminating split-brain state).
  3. Fixed ego-depth self-occlusion X-center bias on `cleaning_sponge` and `household_cup` in `perception/scene_tracker.py` (cutting stress perception error to `4.3 mm`), separated `serving_tray` (`[-0.142, -0.038]`) from `laundry_box` (`[-0.033, +0.117]`), and implemented CAN-FD MIT setpoint bus delay in `sim/engine.py`.
  4. Added adaptive `waist_yaw` shoulder-roll clearance check during cup tray transport and 3-DoF position IK (`±0.050 m` squeeze) for bimanual laundry carrying.
- **Extended Presets & SpatialMemory (v0.3.0):**
  1. Added `laundry_wardrobe` articulated MuJoCo scene (`description/laundry_wardrobe_scene_gen.py`) with hinged washer door + motorized spin drum, overhead drying rack, steam iron + silicone rest pad, hinged wardrobe cabinet, organizer shelf, and Turkish/English `SpatialMemory` (`cognitive/spatial_memory.py`).
  2. Resolved washer door arc collision (`r >= 0.187 m`), 3-DoF upright wrist pre-hover over garment, smooth `alpha` gaze blending in `_run_interpolated_phase`, high top-clearance arc in `_close_wardrobe_door`, under-roof wardrobe extraction (`z=0.818..0.830 < 0.932`), and `reset_or_continue(False)` settle on `entry is None` standalone fetch.
