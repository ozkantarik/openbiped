# 6. `OB-QR-54` Extension Modules & Torso Mini-PC Cloud-AI Architecture

OpenBiped hardware extensibility combines a **standardized tool-changer wrist (`OB-QR-54`)** with a **three-layer safety-isolated Mini-PC + Cloud AI software stack**.

---

## 1. `OB-QR-54` Quick-Release Electrical & Mechanical Standard

Because `wrist_pitch` uses a `QDD_MICRO` (`12 N·m` peak / `4.5 N·m` continuous) actuator and `XT30(2+2)` blind-mate blades cannot be twisted during mating:
- **Linear Positive-Undercut V-Dovetail:** Exact `60°` side cheek taper (`35.8 mm` poka-yoke floor × `10.5 mm` pocket, uniform `0.35 mm/side` FDM clearance), `8.0 mm` solid rear hard backstop, asymmetric `+1.5 mm` poka-yoke step against reversed insertion, `1.5 mm` `TPU 95A` gasket, and an `8.2 mm` radial cheek slot (`>= 2.0 mm` front cheek lip) accepting an **`M8 × 1.0` stainless spring indexing plunger (`Ø4.0 mm` shear pin)**.
- **Hot-Swap SELV Power + CAN-FD Auto-Discovery (`XT30PB(2+2)`):**
  - Wet kitchen and cleaning toolheads receive **`TPS25982` eFuse-protected `12V / 6A` SELV** per arm from the `12V 150W` isolated DC-DC rail (never raw `48V` battery bus!).
  - Each module carries an `$4` `STM32G0B1` **Tool-Tag PCB** on `can2`/`can3` broadcasting `tool_can_id`, `mass_kg`, `tcp_offset_m`, and `forearm_bypass_required` (`description/extension_registry.py`).

### Printable Extension Families (`cad/stl/extensions/`, `cad/extensions_plan.json`)

| Module ID | CAN ID | Power | STL (`<= 194 mm`) | Design & Real-World Engineering |
| :--- | :---: | :---: | :--- | :--- |
| `parallel_gripper` | `0x21` | `12V 4A` | `gripper_module_obqr54.stl` | Default 2-finger parallel jaw (`0.32 kg`), hot-swappable so dead gripper mass drops off during cleaning/cooking |
| `kitchen_utensil` | `0x22` | `12V 3.5A` | `ext_kitchen_utensil_coupler.stl` | `PA12-CF` collet chuck holding commercial **304/316 stainless steel** spatula/ladle/whisk (`Ø12 mm` shaft) — **zero 3D-print polymer food contact** |
| `kitchen_pan_hook` | `0x23` | Passive | `ext_kitchen_pan_hook.stl` | Anti-twist dual-lug skillet/saucepan handle cradle (`0.21 kg`) |
| `rotary_scrubber` | `0x24` | `12V 5A` | `ext_cleaning_rotary_scrubber.stl` + `ext_cleaning_forearm_tank_collar.stl` | `12V 35W` gearmotor (`Ø90 mm` brush) + `160 mm` dorsal TPU squeegee + **`Ø50 mm` forearm load-bypass collar** holding `250 mL` HDPE bottle & peristaltic pump |
| `utility_caddy` | `0x25` | Passive | `ext_utility_caddy_basket.stl` | Perforated `PETG` carrying basket (`1.5 kg` payload) with closed floor + external rear `Ø50.4 mm` forearm apron (`194×188×106 mm`) |

All three closed-loop simulation skills (`prepare_meal_utensil`, `scrub_and_squeegee_clean` using zero-oracle `EgocentricDepthCamera`, and `carry_utility_caddy` wrapping bimanual carry dynamics as a forearm-bypass feedforward proxy) register cleanly into `@register_chore`, CLI (`openbiped chore run <name>`), and `OpenBipedMCPServer`.

---

## 2. Torso Mini-PC + Cloud-Connected AI Architecture

```mermaid
flowchart LR
    CLOUD["Cloud AI / VLM Planner (0.5–5 Hz)"] <-- "TLS / HMAC + <=1.5s Lease TTL" --> GW["Layer 2: cognitive/cloud_bridge.py"]
    GW --> MCP["Layer 1 (Mini-PC): OpenBipedMCPServer + ONNX 50Hz + SpatialMemory"]
    MCP --> SAFE["Layer 0 (Mini-PC SCHED_FIFO 500Hz): SafetySupervisor + BalanceWBC"]
    SAFE --> BUS["4x Isolated CAN-FD (can0..can3) + 48V Contactor E-Stop"]
```

### Physical Torso Packaging (`160 × 260 × 320 mm`)
- **Lower-Rear Vertical Battery (`torso_battery_tray_rear.stl`):** Places the `2.65 kg` `48V 12Ah` pack edge-on (`70 mm` X-thickness) directly above `waist_pitch`, minimizing forward pitch gravity torque and leaving an unobstructed `78 mm` front electronics corridor.
- **Lower-Front Isolated Power Stage:** `48V 100A` E-Stop Contactor (+ `47 Ω 10 W` precharge) cuts ONLY `48V` motor bus while keeping `19V` Mini-PC (`95 W` isolated DC-DC) and `12V` SELV (`150 W` isolated DC-DC, `6A` eFuse per wrist) online for telemetry and safe fault logging.
- **Upper-Front Avionics Sled (`torso_minipc_dcdc_carrier.stl`):** Mounts a `115 × 115 × 45 mm` x86 NUC/Ryzen or Jetson Orin NX on `4× M3` silicone vibration isolators alongside dual isolated dual-channel `USB-CAN-FD` adapters (`can0`: Left Leg+Waist, `can1`: Right Leg, `can2`: Left Arm+Ext, `can3`: Right Arm+Neck+Ext).
- **Chimney Thermal Airflow (`torso_cooling_fan_shroud.stl`):** Filtered lower side intakes -> upward flow past DC-DC & Mini-PC -> `2× 60×60×15 mm` PWM rear-upper exhaust fans (directing heat away from `head_rgbd` camera).

### Safety Guarantees (`cognitive/cloud_bridge.py`)
1. **Strict Semantic Allowlist (`ALLOWED_CLOUD_TOOLS`):** Cloud AI can never inject raw joint torques or bypass `SafetySupervisor`.
2. **Dead-Man Lease Watchdog (`max_command_lease_ttl_s = 1.5 s`):** If Wi-Fi/LTE drops mid-motion, `check_lease_watchdog()` automatically returns the Mini-PC to active balanced `stand`.
3. **Run Locally / Test Offline:** `openbiped cloud --dry-run` (or start live gateway with `openbiped cloud --port 8770`).
