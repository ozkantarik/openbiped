# OpenBiped Living Work Board

Tracks execution phases, task statuses (`[PENDING]`, `[IN_PROGRESS]`, `[VERIFIED]`, `[BLOCKED]`), root-cause diagnostics, and measured verification metrics.

## Phase Status Overview

| Phase | Scope | Status | Gate Result |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Environment Bootstrap & Governance | `[VERIFIED]` | Gate 0 passed (`pytest` 2/2, `ruff` clean, commit `7fdddb0`) |
| **Phase 1** | Parametric Mechanical Design, BOM & Description | `[VERIFIED]` | Gate 1 passed (31.100 kg, 23 DoF, 0 warnings, 8 floor-only contacts) |
| **Phase 2** | Headless Simulation & Telemetry Engine | `[VERIFIED]` | Gate 2 passed (5s drop test upright, GRF ~305 N, PNG/NPZ/JSONL telemetry) |
| **Phase 3** | Kinematics, State Estimation & Whole-Body Control | `[VERIFIED]` | Gate 3 passed (IK < 2e-7 m, 10s noisy stand + 25N pushes max_tilt=3.50 deg, 5s walk x=0.512 m) |
| **Phase 4** | RL Environment, PPO & ONNX Sim2Sim Pipeline | `[VERIFIED]` | Gate 4 passed (Gymnasium env, deterministic NumPy PPO, ONNX export & 5s Sim2Sim < 2 ms) |
| **Phase 5** | HAL, CAN-FD, Safety Supervisor & ROS 2 Bridge | `[VERIFIED]` | Gate 5 passed (CAN-FD MIT 8-byte roundtrip, 20ms watchdog, thermal/E-stop latch, HAL swap) |
| **Phase 6** | Cognitive Skills, Behavior Tree & MCP Server | `[VERIFIED]` | Gate 6 passed (JSON-RPC stdio MCP closed-loop MuJoCo & safety rejection) |
| **Phase 7** | Engineering Handbook, Master CI Gate & Final Push | `[VERIFIED]` | Gate 7 passed (`make verify-all` 100% green) |

## Measured Verification Metrics
*(Populated strictly from verified tool/test outputs at each Gate.)*

- **Target DoF:** 23 active DoF (12 leg + 1 torso + 8 arm + 2 head), 31.100 kg
- **Physics Timestep / Control Rates:** 500 Hz physics (2 ms) / 50 Hz high-level
- **IK Position Error:** Max `1.36e-7 m`, Mean `5.09e-8 m` (20 random reachable targets)
- **Standing Balance Duration:** `10.0 s` under IMU/encoder noise (`min_z = 0.7419 m`)
- **Push Recovery Impulse:** Survived `2.5 N·s` (`25 N x 0.1 s`) lateral & frontal torso pushes (`max_tilt = 3.17 deg`)
- **Closed-Loop LIPM Walking (5.0 s):** `0.512 m` forward travel (`min_z = 0.7200 m`, `max_tilt = 7.21 deg`)
- **ONNX Inference Latency:** Mean `0.084 ms`, P95 `0.108 ms` (250 steps @ 50 Hz)
- **Total Passing Tests:** `16 passed` across 6 test modules (`ruff check .` 0 errors)

## Diagnostic & Root-Cause Log
- **Phase 2/3 Standing Pitch Sag:** Uncompensated joint PD sagged backward under gravity; fixed via Jacobian-transpose leg support feedforward (`compute_gravity_feedforward`) and foot-offset centering (`0.020 m`).
- **Phase 3 Estimator & Roll Sign Verification:** MuJoCo `<accelerometer>` outputs proper acceleration `a - g`, requiring `acc_roll = atan2(-ay, az)` and `alpha_att = 0.004` to reject contact impact spikes; verified `ankle_roll` and `hip_roll` signs directly in MuJoCo (`ankle_roll < 0` pushes pelvis right `-Y`).
- **Phase 3 Walking Stability:** Fixed `hip_yaw` damping sign, added smooth double-support weight blending, and introduced `com_vel_x_ref`/`com_vel_y_ref` velocity tracking so balance feedback supports planned locomotion instead of fighting forward/lateral sway.
