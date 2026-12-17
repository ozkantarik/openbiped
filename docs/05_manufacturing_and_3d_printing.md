# 5. Home 3D Printing & Hybrid Structural Build Plan (`220×220×220 mm`)

Every OpenBiped structural bracket, split limb clevis, 4-shell open-C torso skin, foot sole, battery sled, and Mini-PC avionics tray fits within a **safe `210 × 210 × 205 mm` print envelope** for standard **`220 × 220 × 220 mm` home FDM printers** (Bambu Lab P1S/X1C, Prusa MK4S/Core One, Ender-3/V3 KE, Qidi, Voron).

Generate all verified watertight binary STL files and `cad/build_plan.json` directly from `config/robot_spec.yaml`:

```bash
openbiped cad
```

---

## 1. Hybrid Polymer + Carbon-Fiber Structural Strategy

At **31.10 kg** total mass and **100 N·m** peak knee/hip pitch torque, unreinforced PLA or pure PETG cannot carry full walking bending loads without thermal softening (`Tg ≈ 55 °C` near QDD motor cans) or creep. OpenBiped solves this cleanly while keeping every custom part printable at home:

1. **Long-Span Bending Carried by COTS Carbon Tubes & 2020 Cage:**
   - **Thigh (`340 mm`):** Twin parallel **`Ø20 × 16 × 280 mm` 3K twill CF tubes** (`±28 mm` spacing) clamped by coaxial `PA12-CF15` bearing clevises (`160×96×36 mm`) + bolted clamshell halves (`46×96×20 mm` each, `40 mm` pair, `M4×85`). *(Optional Pure-FDM CF-tubeless fallback for slow gantry-assisted tests: `thigh_scarf_spar_fdm_fallback.stl`, `192×76×36 mm` with `50 mm` double-shear lap bolts).*
   - **Shin (`330 mm`):** Twin parallel **`Ø16 × 12 × 270 mm` 3K CF tubes** (`±23 mm` spacing) + coaxial `shin_bearing_clevis` (`140×82×34 mm`) & `shin_cf_clamp_block` clamshells (`40×82×18 mm` each, `36 mm` pair, `M4×80`) + upright `F6805-2RS` `ankle_roll_clevis`.
   - **Upper Arm (`230 mm`):** Single hollow **`Ø22 × 19 × 180 mm` 3K CF spar** with bolted clamshell `upper_arm_cf_clamp_block` (`38×56×18 mm` each, `36 mm` pair, `M4×70`, coaxial CAN-FD + 12V SELV wiring).
   - **Torso (`160 × 260 × 320 mm`):** `4× 300 mm` **`2020` T-slot aluminum internal roll cage** wrapped by **4 mirrored open C-skin shells** (`160 × 130 × 160 mm`, zero center dividing wall) with an upper **`M8` overhead gantry safety eyebolt**.
2. **Double-Shear Fasteners & Bearings (Zero Plastic-Thread Torque):**
   - Primary QDD joints tighten with **`Grade 12.9 DIN 912` M4/M5 thru-bolts + `DIN 985` Nyloc nuts + `DIN 9021` wide washers + `2× ISO 8734 Ø4 mm` hardened steel dowel pins** (never pull high-torque joint shear through brass heat-set inserts!).
   - **`Ruthex` M3/M4 brass heat-set inserts** are reserved for inspection covers, IMU (`Pelvis` aluminum bottom plate), Mini-PC vibration dampers, DC-DC buck mounts, and fan shrouds.

---

## 2. Printer Slicer Profiles (`0.6 mm` Hardened Nozzle)

| Group | Filament | Nozzle / Layer | Walls / Top-Bot | Infill | Print Orientation | Post-Process |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pelvis, Yokes, Ankle Fork, Soles, `OB-QR-54`** | `PA12-CF15` (or `PET-CF17`) | `0.6 mm` / `0.24 mm` | `6 walls (3.6 mm)` / `8 layers` | `40–45% Gyroid` | **Side-lying XY** (fibers wrap bearing rings) | Anneal `80 °C × 4 h` (weighted flat) |
| **Torso Shells, Mini-PC Sled, Forearm, Head** | `PETG-CF` / Tough `PETG` | `0.6 mm` / `0.24 mm` | `5 walls (3.0 mm)` / `6 layers` | `25–30% Gyroid` | Upright / Flat XY | None (`PLA` strictly prohibited) |
| **4-Corner Foot Ground Pads (`×8`)** | `TPU 95A` | `0.4 mm` / `0.20 mm` | `3 walls` | `25% Gyroid` | Flat XY | Direct M4 washer or cyanoacrylate |

Total printed polymer across the **62 primary parts** (`18` primary STL designs + `1` optional pure-FDM thigh scarf fallback): **`5.89 kg`** (`~7 × 1 kg` filament spools including brim/supports, matched 1:1 to `hardware/sizing.py` BOM).

---

## 3. 19-Plate Home Build Sequence (`cad/build_plan.json`)

| Plate | Part ID | Qty | Max Box (`mm`) | Key COTS Interface |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `pelvis_half_shell` | 2 | `140 × 148 × 42` | `3× F6808-2RS`, `136×250×3 mm` 6061-T6 splice plate, exact `±105.0 mm` hip_yaw |
| 2–3 | `thigh_bearing_clevis` / `thigh_cf_clamp_block` | 4 + 8 | `160 × 96 × 36` | `Ø20 mm` CF tubes (`±28 mm`), coaxial `22×42.5 mm` M4 clamshell + `ISO 8734` pins |
| 4 | `thigh_scarf_spar_fdm_fallback` *(opt)* | 4 | `192 × 76 × 36` | Optional zero-CF-tube `50 mm` lap-jointed FDM thigh spar |
| 5–6 | `shin_bearing_clevis` / `shin_cf_clamp_block` | 4 + 8 | `140 × 82 × 34` | `Ø16 mm` CF tubes (`±23 mm`), coaxial `16×36 mm` M4 clamshell |
| 7–9 | `foot_rigid_sole` + `ankle_roll_clevis` + `foot_tpu_pad` | 2 + 2 + 8 | `210 × 106 × 56` | `4×` 50 kg loadcells @ `±88.2, ±39.9 mm`, captive `±24 mm` M4 T-slots |
| 10–11 | `torso_shell_left` + `torso_shell_right` | 2 + 2 | `160 × 130 × 160` | `4× 300 mm` `2020` Al rails + `M4` T-nuts (open interior cavity) |
| 12–14 | `torso_battery_tray_rear` / `minipc_dcdc_carrier` / `cooling_fan_shroud` | 1 + 1 + 1 | `145 × 206 × 12` | Vertical `48V 12Ah` `XT90-S`, `115×115` Mini-PC, `2× 60 mm` PWM fans |
| 15–17 | `upper_arm_bearing_clevis` / `upper_arm_cf_clamp_block` / `forearm_wrist_qr_mount` | 4 + 8 + 2 | `132 × 64 × 36` | `Ø22 mm` CF clamshell (`18×38 mm`), `OB-QR-54` `8 mm` backstop + radial M8 slot |
| 18–19 | `gripper_module_obqr54` + `head_rgbd_shell` | 2 + 1 | `148 × 148 × 82` | Module `#0` gripper (`0x21`) + 1-comp solid-floor RGB-D head (`F6803` neck) |

---

## 4. Verification Step After Printing & Assembling Each Limb

1. Dry-fit bearings (`F6808/F6805/F6803`) at warm `40 °C` press; verify zero radial slop on `Ø4 mm` dowel pins.
2. Torque `M4/M5 Gr12.9` Nyloc bolts with `DIN 9021` washers; check zero resistance along internal CF cable conduits.
3. Run `openbiped validate` (`31.100 kg`, `32 DoF`) and `openbiped doctor` after connecting the CAN-FD buses (`can0..can3`) on the torso Mini-PC.
