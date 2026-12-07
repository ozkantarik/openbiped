# 3. Sim-to-Real, HAL & Safety Architecture

## Control Timing Hierarchy
1. **500 Hz Low-Level Layer (`2 ms`):** `SafetySupervisor` clamping + `MuJoCoHAL` / `MockCANBusHAL` MIT-mode PD + feedforward (`p_des, v_des, kp, kd, t_ff`).
2. **50 Hz Policy / Gait Layer (`20 ms`):** `ONNXPolicyRunner` (CPU `onnxruntime`, `< 0.2 ms` inference) or `LIPMGaitPlanner` (100 Hz IK reference).
3. **Async Cognitive Layer:** `OpenBipedMCPServer` JSON-RPC 2.0 stdio bridge gated by `BehaviorArbiter`.

## MIT CAN-FD Protocol (`hal/can_protocol.py`)
Every 8-byte CAN-FD frame packs `(p_des: 16b, v_des: 12b, kp: 12b, kd: 12b, t_ff: 12b)` deterministically with `< 5e-4 rad` position quantization and `< 0.08 N·m` torque quantization.

## Non-Bypassable Safety Invariants (`hal/safety.py`)
- **Joint Position & Velocity Clamping:** Enforces soft margins inside URDF/MJCF limits.
- **Thermal Derating:** Lumped RC winding temperature model derates peak torque above `85 °C` and cuts output at `115 °C`.
- **20 ms Watchdog:** Stalled control loops automatically drop to safe damping (`kp = 0`, `kd = 4.0`, `t_ff = 0`).
- **E-Stop Latch:** Tilt `> 45°`, pelvis drop `< 0.35 m`, or any `NaN`/`Inf` latches `estopped = True` until explicit operator reset (`reset_estop()`).
