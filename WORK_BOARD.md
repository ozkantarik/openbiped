# OpenBiped Living Work Board

Tracks execution phases, Series 2 domestic upgrades, task statuses (`[PENDING]`, `[IN_PROGRESS]`, `[VERIFIED]`, `[BLOCKED]`), root-cause diagnostics, and measured verification metrics.

## Phase Status Overview

| Phase | Scope | Status | Gate Result |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Environment Bootstrap & Governance | `[VERIFIED]` | Gate 0 passed (`pytest` 2/2, `ruff` clean, commit `7fdddb0`) |
| **Phase 1** | Parametric Mechanical Design, BOM & Description | `[VERIFIED]` | Series 2 (`v0.2.0`) passed: 31.100 kg, 32 DoF, 0 warnings, 8 floor-only contacts |
| **Phase 2** | Headless Simulation & Telemetry Engine | `[VERIFIED]` | Gate 2 passed (5s drop test upright, GRF ~305 N, PNG/NPZ/JSONL telemetry) |
| **Phase 3** | Kinematics, State Estimation & Whole-Body Control | `[VERIFIED]` | Gate 3 passed (IK `1.86e-7 m`, 10s noisy stand + 25N pushes `max_tilt=1.91 deg`, 5s walk `x=0.591 m`) |
| **Phase 4** | RL Environment, PPO & ONNX Sim2Sim Pipeline | `[VERIFIED]` | Gate 4 passed (32-DoF Gymnasium env, NumPy PPO, ONNX export & 5s Sim2Sim `0.132 ms`) |
| **Phase 5** | HAL, CAN-FD, Safety Supervisor & ROS 2 Bridge | `[VERIFIED]` | Gate 5 passed (CAN-FD MIT 8-byte roundtrip, 20ms watchdog, thermal/E-stop latch, HAL swap) |
| **Phase 6** | Cognitive Skills, Behavior Tree & MCP Server | `[VERIFIED]` | Gate 6 passed (JSON-RPC stdio MCP closed-loop MuJoCo, household chore tool & safety rejection) |
| **Phase 7** | Engineering Handbook, Master CI Gate & Final Push | `[VERIFIED]` | Gate 7 passed (`make verify-all` 18/18 green) |
| **Series 2** | Domestic Household Design & 4 Chore Simulations | `[VERIFIED]` | All 4 chores (`cup`, `wipe`, `drawer`, `bimanual`) passed real MuJoCo contact physics |

## Measured Verification Metrics (Series 2 / v0.2.0)
- **Target DoF:** 32 active DoF (12 leg + 2 torso yaw/pitch + 12 arm w/ wrists + 4 parallel grippers + 2 head), 31.100 kg
- **Physics Timestep / Control Rates:** 500 Hz physics (2 ms) / 50 Hz high-level
- **IK Position Error:** Max `1.86e-7 m`, Mean `5.16e-8 m` (20 random reachable targets)
- **Standing Balance Duration:** `10.0 s` under IMU/encoder noise (`min_z = 0.7427 m`)
- **Push Recovery Impulse:** Survived `2.5 N·s` (`25 N x 0.1 s`) lateral & frontal torso pushes (`max_tilt = 1.91 deg`)
- **Closed-Loop LIPM Walking (5.0 s):** `0.591 m` forward travel (`min_z = 0.7194 m`, `max_tilt = 14.47 deg`)
- **ONNX Inference Latency (32 DoF):** Mean `0.132 ms`, P95 `0.213 ms` (250 steps @ 50 Hz)
- **Household Chores:** Cup lift `0.102 m` / tray `0.0847 m` (`79.09 N` grip), Wipe `0.0784 m`, Drawer `0.1459 m`, Walk+Bimanual lift `0.1411 m` walk / `0.080 m` lift
- **Residual Push-Recovery Curriculum (Issue #15):** `ResidualLocomotionEnv` (14-DoF residual on the LIPM/DCM baseline) injects seeded `10-25 N` horizontal `torso_link` pushes (`0.1 s`, level-adaptive spacing/force); smoke-trained `artifacts/openbiped_residual_walk.onnx` (`obs 89 -> act 14`) completed a 6 s max-level rollout (pushes `19.8-24.2 N`, seed 7) without falling
- **Total Passing Tests:** `21 passed` across 8 test modules (`ruff check .` 0 errors)

## Diagnostic & Root-Cause Log
- **Phase 2/3 Standing Pitch Sag:** Uncompensated joint PD sagged backward under gravity; fixed via Jacobian-transpose leg support feedforward (`compute_gravity_feedforward`) and foot-offset centering (`0.020 m`).
- **Phase 3 Estimator & Roll Sign Verification:** MuJoCo `<accelerometer>` outputs proper acceleration `a - g`, requiring `acc_roll = atan2(-ay, az)` and `alpha_att = 0.004` to reject contact impact spikes; verified `ankle_roll` and `hip_roll` signs directly in MuJoCo.
- **Phase 3 Walking Stability:** Fixed `hip_yaw` damping sign, added smooth double-support weight blending, and introduced `com_vel_x_ref`/`com_vel_y_ref` velocity tracking.
- **Series 2 Manipulation & Household Contact Physics:**
  1. Added `waist_pitch`, 2-DoF wrists, and high-friction 4-DoF parallel jaw grippers; updated `SafetySupervisor` soft margin (`min(0.02, 0.05 * span)`) for 4 cm prismatic jaws.
  2. Implemented 2-stage bounded-step `solve_arm_ik` (position first, then 6D orientation) and widened `wrist_pitch` (`±1.75 rad`) & `shoulder_roll` adduction (`0.55 rad`) to prevent wrist-limit local minima during bimanual and cross-body reaches.
  3. Added high counter-clearing pre-grasp waypoints and a realistic narrow T-bar drawer flange (`3.6 cm` front lip cleared by `8.4 cm` open jaws) for deterministic closed-loop grasping and drawer pulling.
