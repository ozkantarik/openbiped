# Build Your Own Custom Humanoid in 5 Minutes

OpenBiped generates its **MuJoCo MJCF**, **URDF**, **analytical FK/IK kinematics**, **actuator BOM**, **power budget**, **SafetySupervisor limits**, and **3D WebGL Studio geometry** from **one single source of truth**:

`config/robot_spec.yaml`

You never edit link masses, inertia tensors, joint limits, or torque bounds in multiple files.

---

## Step 1: Clone & Verify (`30 seconds`)

```bash
git clone https://github.com/ozkantarik/openbiped.git
cd openbiped
uv venv && uv pip install -e ".[dev]"
openbiped doctor
```

## Step 2: Fork `config/robot_spec.yaml` for Your Morphology

Want a **65 cm desktop mini-humanoid** (8–12 kg) or a **1.55 m workshop humanoid** (45 kg)? Adjust the parametric dimensions, masses, and `actuator_families` in `config/robot_spec.yaml`:

```yaml
robot:
  name: my_mini_biped
  nominal_standing_pelvis_z_m: 0.42
  total_target_mass_kg: 11.4

dimensions:
  thigh_length_m: 0.190
  shin_length_m: 0.185
  hip_offset_y_m: 0.072
  shoulder_offset_y_m: 0.125
  upper_arm_length_m: 0.140
  forearm_length_m: 0.130
```

Look up each joint's `can_id`, `family` (`QDD_LARGE`, `QDD_MEDIUM`, `QDD_SMALL`, `QDD_MICRO`), and `kp`/`kd` defaults in the same YAML.

## Step 3: Compile & Validate Physics + BOM (`5 seconds`)

```bash
openbiped validate
```

This single command automatically:
1. Generates `description/mjcf/openbiped.xml`, `scene.xml`, `household_scene.xml`, `laundry_wardrobe_scene.xml`, and `description/urdf/openbiped.urdf`.
2. Recomputes `hardware/bom.csv`, `hardware/bom.json`, and `hardware/power_budget.md` (peak squat margin, walking runtime, battery Wh sizing).
3. Verifies triangle-inequality inertia tensors, mass conservation, zero standing self-collisions, symmetric left/right FK, and updates `description/manifest.json` SHA-256 checksums.

## Step 4: Test in Zero-GPU Browser Studio (`10 seconds`)

```bash
openbiped studio --port 8765
```

Open `http://127.0.0.1:8765` in any browser to orbit your new morphology, inspect `mj_multiRay` head depth, apply `25 N` pushes, and run chores.

## Step 5: Deploy to Real QDD Actuators (MIT CAN-FD)

Connect your USB-to-CAN-FD adapter (`can0`, 1 Mbps nominal / 5 Mbps data) supporting MIT-protocol actuators (Damiao, MyActuator, RobStride, ODrive):

```python
from hal.socketcan_hal import LinuxSocketCANHAL
from hal.interface import ActuatorCommand

hal = LinuxSocketCANHAL(channel="can0")  # SafetySupervisor wraps every frame
state = hal.read_sensors()
```

Run `LinuxSocketCANHAL(dry_run=True)` first to verify every CAN-FD frame offline before powering 48V bus actuators!
