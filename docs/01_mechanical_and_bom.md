# 1. Mechanical Design & Bill of Materials

## Target Morphology
- **Height:** ~1.30 m (standing pelvis center `z = 0.7438 m`, head crown `~1.32 m`)
- **Total Mass:** `31.100 kg` (single source of truth in `config/robot_spec.yaml`)
- **Active DoF:** `32` (`12` leg + `2` torso yaw/pitch + `12` arm with 2-DoF wrists + `4` parallel gripper jaws + `2` head)
- **Bus Voltage:** `48 V` DC (`576 Wh` 13S Li-Ion pack, `1.62 h` estimated walking runtime)

## Parametric Generator Pipeline
Running `make validate` invokes:
1. `description/generator.py` -> writes `description/mjcf/openbiped.xml`, `description/mjcf/scene.xml`, `description/urdf/openbiped.urdf`, and `description/manifest.json` (SHA-256 checksums).
2. `hardware/sizing.py` -> exports `hardware/bom.csv`, `hardware/bom.json`, and `hardware/power_budget.md` with static squat and `1.0 m/s` walking torque & thermal margins.
3. `scripts/validate_model.py` -> enforces mass conservation, positive-definite inertia tensors, left/right kinematic symmetry, zero standing self-collisions, and SHA-256 manifest integrity.

## QDD Actuator Families
| Family | Model | Gear Ratio | Peak Torque | Cont. Torque | Max Vel | Joints |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `QDD_LARGE` | OB-QDD-8015 | 9.0:1 | 100 N·m | 38 N·m | 16 rad/s | Hip Roll, Hip Pitch, Knee Pitch (`6`) |
| `QDD_MEDIUM` | OB-QDD-6012 | 7.5:1 | 60 N·m | 22 N·m | 20 rad/s | Hip Yaw, Ankle Pitch, Waist Yaw, Waist Pitch (`6`) |
| `QDD_SMALL` | OB-QDD-4508 | 6.0:1 | 28 N·m | 10 N·m | 24 rad/s | Ankle Roll, Shoulder Pitch, Shoulder Roll (`6`) |
| `QDD_MICRO` | OB-QDD-3006 | 5.0:1 | 12 N·m | 4.5 N·m | 28 rad/s | Shoulder Yaw, Elbow, Wrist Yaw/Pitch, Neck Yaw/Pitch (`10`) |
| `GRIPPER_LINEAR` | OB-LIN-2204 | 1.0:1 | 65 N force | 30 N force | 0.25 m/s | Left & Right Parallel Finger Jaws (`4`) |
