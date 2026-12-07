# ADR 0001: Core Architecture Decisions for OpenBiped

## Context
OpenBiped aims to provide an accessible, clean-room, open-source humanoid robotics stack that runs identically on consumer laptops/ARM64 hardware without requiring physical robot hardware or heavy monolithic middleware.

## Decisions
1. **Single-Source Parametric YAML (`config/robot_spec.yaml`):** Generate MJCF, URDF, BOM, and kinematics dynamically from one file rather than maintaining disconnected hand-edited models.
2. **Pure Python + MuJoCo + NumPy + ONNX Runtime Core:** Avoid heavyweight training frameworks or mandatory ROS 2 installations in the core dependency graph; isolate ROS 2 behind an optional dictionary-compatible bridge (`hal/ros2_bridge.py`).
3. **Pure-NumPy Actor-Critic PPO + Direct ONNX Graph Export:** Implement deterministic GAE-PPO in pure NumPy and emit `.onnx` graphs directly via `onnx.helper` with embedded normalization and metadata (`joint_order`, `action_scale_rad`, `default_q`, `control_hz`).
4. **Non-Bypassable Safety Supervisor inside HAL:** Place joint/thermal/watchdog/E-stop enforcement directly inside `RobotHAL.write_commands()` so neither classical controllers, RL policies, nor LLM MCP tool calls can bypass safety limits.

## Consequences
- Full stack (`pytest`, MuJoCo 500 Hz sim, ONNX inference, MCP server) installs in under 60 seconds and runs on both `x86_64` and `aarch64` Linux.
- Contributors and AI agents can swap `MuJoCoHAL` for real CAN-FD hardware drivers without modifying upper control or cognitive layers.
