# 4. Series 2 Domestic Household Chores

OpenBiped **Series 2 (`v0.2.0`)** upgrades the humanoid from 23 DoF locomotion-only to **32 DoF domestic loco-manipulation**:
- **Torso Pitch (`waist_pitch`)** for leaning safely over countertops, low tables, and drawers.
- **6-DoF Dexterous Arms** (`wrist_yaw`, `wrist_pitch`) with two-stage bounded-step damped least-squares IK (`control/kinematics.py`).
- **4-DoF Parallel Jaw Grippers** (`left_finger_left/right`, `right_finger_left/right`) with high-friction pads and finger contact sensors.
- **MuJoCo Kitchen & Living Scene** (`description/mjcf/household_scene.xml`): counter (`z = 0.76 m`), ceramic mug (`0.18 kg`), cleaning sponge (`0.10 kg`), T-bar sliding drawer (`1.0 kg`), and bimanual laundry parcel (`0.35 kg`).

## Verified Household Simulation Tasks (`control/household_tasks.py`)
1. **`pick_and_place_cup`:** High counter-clearing pre-grasp, parallel-jaw grasp, vertical lift, lateral transport, and placement on serving tray.
2. **`wipe_table_surface`:** Coordinated `waist_yaw` + left-arm scrubbing sweep pushing cleaning sponge across countertop.
3. **`open_drawer`:** Approaching T-bar drawer flange with open jaws, interlocking behind stem, and pulling open along slide axis while bracing bipedal stance.
4. **`bimanual_carry_laundry`:** Closed-loop LIPM approach walk up to counter followed by bimanual clamping and lifting of the laundry parcel.

All 4 chores are callable directly over JSON-RPC via the `run_household_chore` MCP tool (`cognitive/mcp_server.py`).
