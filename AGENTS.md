# OpenBiped Engineering Conventions & Agent Guidelines

This document defines the architectural rules, physics invariants, and verification gates for **OpenBiped** contributors (human engineers and AI coding agents).

## 1. Coordinate Frames & Units (Strict SI)
- **World Frame:** Right-handed Cartesian, `+X` forward, `+Y` left, `+Z` up. Gravity = `(0, 0, -9.81) m/s^2`.
- **Base / Pelvis Link:** Local `+X` forward, `+Y` left, `+Z` up at neutral standing pose.
- **Units:** Lengths in meters (`m`), masses in kilograms (`kg`), angles in radians (`rad`), angular velocities in `rad/s`, torques in Newton-meters (`N·m`), time in seconds (`s`).

## 2. Single Source of Truth (`config/robot_spec.yaml`)
- All link dimensions, masses, inertia tensors, gear ratios, torque limits, velocity limits, and joint ranges MUST be generated parametrically from `config/robot_spec.yaml` via `description/generator.py` and `hardware/sizing.py`.
- Never hardcode link lengths, joint names, or actuator limits inconsistently across `sim/`, `control/`, `learning/`, or `hal/`.

## 3. Clean Layer Separation (Sim-to-Real Contract)
- `description/`: Parametric MJCF & URDF generation + SHA-256 manifest.
- `hardware/`: Motor sizing, BOM, and power/thermal budget.
- `sim/`: Deterministic MuJoCo engine (500 Hz physics), domain randomization, disturbance injection, and telemetry plotting.
- `perception/`: CPU `mj_multiRay` egocentric depth (`EgocentricDepthCamera`), zero-oracle `TabletopPerceptionPipeline`, and `ActiveGazeController`.
- `control/`: Analytical FK/IK/CoM, state estimator, whole-body balance controller, Capture-Point (DCM) + `SE2WaypointNavigator`, household chore controllers, and ONNX policy runners. Never use `data.xpos` world oracles inside perception/manipulation planning; never import `mujoco` inside runtime control laws.
- `learning/`: 32-DoF locomotion env (`env.py`), 14-DoF Residual DCM env (`residual_env.py`), multiprocessing PPO (`vec_ppo.py`), and ONNX exporters.
- `hal/`: `RobotHAL` (`MuJoCoHAL`, `MockCANBusHAL`, `LinuxSocketCANHAL`), MIT CAN-FD codec, non-bypassable `SafetySupervisor`, and ROS 2 / DDS bridge.
- `cognitive/`: `@register_chore` plugin SDK (`chore_registry.py`), persistent `HouseholdPlanner`, behavior-tree arbiter, and unified JSON-RPC stdio `OpenBipedMCPServer`.
- `viz/`: GPU/X11-free WebGL Three.js `LiveStudioServer` and static replay exporter.
- `openbiped/`: Top-level CLI package (`openbiped doctor|validate|studio|chore|benchmark|mcp`).

## 4. Safety Invariants (Non-Bypassable)
1. **No Raw Unclamped Commands:** Every actuator command from classical control, RL ONNX policy, or cognitive skills MUST pass through `hal/safety.py` (`SafetySupervisor`) or an equivalent bounded PD + torque-clamping stage.
2. **Watchdog Heartbeat:** If control updates stall beyond `20 ms`, actuators transition to safe damping mode (`kp=0, kd=safe_damping, t_ff=0`).
3. **Tilt / Fall E-Stop Latch:** If torso tilt exceeds `45 deg` or pelvis height drops below safety threshold while active, E-stop latches and requires an explicit manual reset.
4. **No Fake Physics Claims:** Never relax test thresholds or mock physics math to pass a gate. Fix the underlying mechanics, kinematics, or controller gains.

## 5. Verification Gates
Before committing any change, run:
```bash
make validate
make test
make lint
```
All commits must leave `WORK_BOARD.md` updated with verified metrics.
