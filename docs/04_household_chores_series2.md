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

All 4 Series 2 kitchen chores (`pick_and_place_cup`, `wipe_table_surface`, `open_drawer`, `bimanual_carry_laundry`) use closed-loop zero-oracle `EgocentricDepthCamera` perception and are callable individually or sequentially (`tidy_kitchen`) over JSON-RPC via `run_household_chore` in `cognitive/mcp_server.py`.

## Extended Household Presets & Episodic Spatial Memory (`control/laundry_wardrobe_tasks.py`)
In addition to the depth-perceived kitchen suite, OpenBiped includes an articulated `laundry_wardrobe` MuJoCo environment (`description/laundry_wardrobe_scene_gen.py`) with a hinged washing machine door + motorized spin drum, overhead drying rack, steam iron + silicone rest pad, hinged wardrobe cabinet, organizer shelf, and multilingual `SpatialMemory` (`cognitive/spatial_memory.py`). *(Transparency note: `wash_and_hang_laundry`, `iron_garment`, and `fold_and_store_wardrobe` track articulated scene state directly while recording placements into `SpatialMemory`, whereas `fetch_remembered_item` queries `SpatialMemory` and approaches via closed-loop MuJoCo control.)*
1. **`wash_and_hang_laundry`:** Hooks and swings open the hinged washer door, loads `laundry_garment` into the drum bay, sweeps the door shut, runs the motorized drum spin cycle, re-opens the door wide, extracts the garment, and hangs it onto the drying rack (`rack_hang_z_m >= 0.945 m`).
2. **`iron_garment`:** Bimanually braces the garment on the ironing board while grasping `steam_iron`, executes pressing strokes across the garment surface (`iron_stroke_m >= 0.06 m`), and parks the iron safely back onto the silicone pad.
3. **`fold_and_store_wardrobe`:** Folds/stages the garment onto the table midline, swings open the hinged wardrobe cabinet door, stores the garment inside the wardrobe shelf, closes the wardrobe door, and records garment & organizer coordinates into `SpatialMemory`.
4. **`fetch_remembered_item` (`query_spatial_memory`):** Queries episodic memory using English or Turkish natural-language aliases (`"gömlek"`, `"kıyafet"`, `"shirt"`, `"eşya"`, `"termos"`), opens the wardrobe door if closed, physically grasps the remembered object, and delivers it cleanly for handover.
