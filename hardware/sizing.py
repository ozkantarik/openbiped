"""Parametric BOM generator and power/torque/thermal budget calculator."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, load_spec


def build_bom(spec: dict[str, Any], tier: str = "pro-qdd") -> list[dict[str, Any]]:
    """Build complete Bill of Materials from robot_spec.yaml ('pro-qdd' or sub-$3.5k 'diy-cycloidal')."""
    if tier not in ("pro-qdd", "diy-cycloidal"):
        raise ValueError(f"Unknown BOM tier '{tier}'. Expected 'pro-qdd' or 'diy-cycloidal'.")
    families = spec["actuator_families"]
    rows: list[dict[str, Any]] = []

    # Realistic continuous/peak limits for DIY PA12-CF15 cycloidal drives (<= 0.18 m/s indoor research tier)
    diy_motor_map = {
        "QDD_LARGE": ("EaglePower 8308 BLDC + OB-CYC-8308 10:1 3D Cycloidal Kit", 10.0, 34.0, 14.0, 0.420, 68.0),
        "QDD_MEDIUM": ("EaglePower 8308 BLDC + OB-CYC-8308 8:1 3D Cycloidal Kit", 8.0, 26.0, 11.0, 0.360, 58.0),
        "QDD_SMALL": ("Tarot 5010 360KV BLDC + OB-CYC-5010 8:1 3D Cycloidal Kit", 8.0, 6.0, 2.5, 0.240, 32.0),
        "QDD_MICRO": ("5010/4008 Outrunner + OB-CYC-5010 Compact 8:1 Cycloidal Kit", 8.0, 4.0, 1.8, 0.165, 24.0),
        "GRIPPER_LINEAR": ("STS3215/MG90S DIY Screw Drive", 1.0, 1.2, 0.6, 0.055, 14.0),
    }

    for j in spec["joints"]:
        fam = families[j["family"]]
        if tier == "diy-cycloidal":
            m_model, ratio, pk_t, ct_t, u_mass, u_cost = diy_motor_map[j["family"]]
            rows.append(
                {
                    "category": "Actuator-DIY",
                    "part_name": f"{j['name']} ({m_model})",
                    "can_id": j["can_id"],
                    "quantity": 1,
                    "gear_ratio": ratio,
                    "peak_torque_nm": pk_t,
                    "cont_torque_nm": ct_t,
                    "unit_mass_kg": u_mass,
                    "unit_cost_usd": u_cost,
                    "subtotal_cost_usd": u_cost,
                }
            )
        else:
            rows.append(
                {
                    "category": "Actuator",
                    "part_name": f"{j['name']} ({fam['motor_model']})",
                    "can_id": j["can_id"],
                    "quantity": 1,
                    "gear_ratio": fam["gear_ratio"],
                    "peak_torque_nm": fam["peak_torque_nm"],
                    "cont_torque_nm": fam["continuous_torque_nm"],
                    "unit_mass_kg": fam["unit_mass_kg"],
                    "unit_cost_usd": fam["unit_cost_usd"],
                    "subtotal_cost_usd": fam["unit_cost_usd"],
                }
            )

    if tier == "diy-cycloidal":
        non_actuator_parts = [
            ("Electronics", "SimpleFOC / ODESC Dual-Ch CAN-FD ESC (16 units)", None, len(spec["joints"]) // 2, 0.042, 22.0),
            ("Electronics", "Raspberry Pi 5 / Jetson Orin Nano Torso Compute (115x115mm bay)", None, 1, 0.290, 149.0),
            ("Electronics", "USB-CAN-FD Isolated Adapter Pair (4 buses)", None, 2, 0.060, 38.0),
            ("Sensors", "ICM-42688 6-Axis IMU + Oak-D Lite / USB3 Stereo Camera", None, 1, 0.095, 115.0),
            ("Sensors", "Foot Force Contact Array (Half-Bridge Loadcells)", None, 2, 0.080, 28.0),
            ("Power", "48V 10Ah 13S Li-Ion Pack + XT90-S E-Stop Contactor + 12V/5V DC-DC", None, 1, 2.750, 245.0),
            ("3D-Print", "PA12-CF15 / PETG-CF / TPU-95A Structural + Cycloidal Discs (8 kg)", None, 1, 8.000, 240.0),
            ("Structure-COTS", "3K CF Tubes + 2020 Torso Cage + AliExpress Bearings + ISO 8734 Pins", None, 1, 6.200, 260.0),
            ("Wiring", "Silicone Power + Twisted CAN-FD Harness + Gr12.9 Fasteners", None, 1, 1.150, 95.0),
        ]
        for cat, name, can_id, qty, umass, ucost in non_actuator_parts:
            rows.append(
                {
                    "category": cat,
                    "part_name": name,
                    "can_id": can_id,
                    "quantity": qty,
                    "gear_ratio": None,
                    "peak_torque_nm": None,
                    "cont_torque_nm": None,
                    "unit_mass_kg": umass,
                    "unit_cost_usd": ucost,
                    "subtotal_cost_usd": round(qty * ucost, 2),
                }
            )
        return rows

    non_actuator_parts = [
        ("Electronics", "CAN-FD Dual-Channel Motor Driver (48V 100A, 16 units = 32 ch)", None, len(spec["joints"]) // 2, 0.045, 42.0),
        ("Electronics", "Onboard Torso Mini-PC (115x115x45mm NUC/Jetson + Wi-Fi/LTE Cloud Link)", None, 1, 0.340, 349.0),
        ("Electronics", "Dual-Channel Isolated USB-CAN-FD ISO1042 Adapter (4 buses)", None, 2, 0.060, 75.0),
        ("Electronics", "STM32G0B1 OB-QR-54 Extension Tool-Tag PCB + XT30PB(2+2)", None, 6, 0.012, 6.5),
        ("Sensors", "Industrial 6-Axis IMU (SPI/UART 1kHz, Pelvis Base Mount)", None, 1, 0.025, 65.0),
        ("Sensors", "Head RGB-D Stereo/ToF Camera Module (USB3)", None, 1, 0.072, 139.0),
        ("Sensors", "Foot Force/Contact Sensor Array (4-point Half-Bridge Loadcell)", None, 2, 0.080, 55.0),
        ("Power", "48V 12Ah 13S Li-Ion Smart Battery Pack + BMS (576 Wh, Vertical Bay)", None, 1, 2.650, 340.0),
        ("Power", "48V 100A E-Stop Contactor + 47R Precharge + Isolated 48V->19V(95W)/12V(150W)/5V DC-DC", None, 1, 0.420, 148.0),
        ("Cooling", "60x60x15mm 12V PWM Torso Exhaust Fan Pair + Silicone Isolators", None, 2, 0.045, 11.0),
        ("3D-Print", "PA12-CF15 Structural Filament (Pelvis/Legs/OB-QR-54 Clamps & Clevises)", None, 1, 3.960, 316.0),
        ("3D-Print", "PETG-CF / TPU-95A Filament (Torso C-Shells/Mini-PC Bay/Head/Foot Pads)", None, 1, 1.930, 76.0),
        ("Structure-COTS", "3K CF Tubes (Thigh/Shin/Arm) + 2020 Torso Cage + 6061-T6 Pelvis Subplate", None, 1, 3.820, 245.0),
        ("Structure-CNC", "7075-T6 / 6061-T6 QDD Output Flanges, Turret Plates & Shaft Couplers (32 DoF)", None, 1, 1.985, 290.0),
        ("Bearings-Pins", "Flanged Bearings (F6808/F6805/F6803) + ISO 8734 Pins + Gr12.9 Fasteners", None, 1, 2.866, 175.0),
        ("Extensions", "OB-QR-54 Core Module #0 Parallel Gripper Carriers & Links", None, 2, 0.320, 48.0),
        ("Wiring", "High-Flex Silicone Power + Twisted CAN-FD Harness + eFuse Harness", None, 1, 1.070, 135.0),
    ]
    for cat, name, can_id, qty, umass, ucost in non_actuator_parts:
        rows.append(
            {
                "category": cat,
                "part_name": name,
                "can_id": can_id,
                "quantity": qty,
                "gear_ratio": None,
                "peak_torque_nm": None,
                "cont_torque_nm": None,
                "unit_mass_kg": umass,
                "unit_cost_usd": ucost,
                "subtotal_cost_usd": round(qty * ucost, 2),
            }
        )
    return rows


def compute_power_and_thermal_budget(spec: dict[str, Any]) -> dict[str, Any]:
    """Verify static squat and 1.0 m/s walking torque, power, and thermal margins."""
    masses = spec["masses_kg"]
    dims = spec["dimensions"]
    families = spec["actuator_families"]
    jmap = {j["name"]: families[j["family"]] for j in spec["joints"]}

    total_mass = (
        masses["pelvis"]
        + masses["waist_yaw_link"]
        + masses["torso"]
        + masses["head"]
        + 2.0 * (masses["hip_yaw_link"] + masses["hip_roll_link"] + masses["thigh"] + masses["shin"] + masses["ankle_pitch_link"] + masses["foot"])
        + 2.0 * (
            masses["shoulder_pitch_link"]
            + masses["shoulder_roll_link"]
            + masses["upper_arm"]
            + masses["forearm"]
            + masses["wrist_yaw_link"]
            + masses["hand_palm"]
            + 2.0 * masses["finger"]
        )
    )
    g = 9.81
    # Upper-body + thigh mass carried above each knee during symmetric 2-leg deep squat (knee flexion 60 deg)
    carried_mass = total_mass - 2.0 * (masses["shin"] + masses["ankle_pitch_link"] + masses["foot"])
    leg_force = 0.5 * carried_mass * g
    knee_lever_squat = dims["thigh_length_m"] * math.sin(math.radians(30.0))  # 60 deg knee flex -> 30 deg thigh tilt
    knee_squat_torque = leg_force * knee_lever_squat * 1.25  # 25% dynamic acceleration factor

    # 1.0 m/s walking: single-leg stance supports full body mass + dynamic push-off (~1.35x BW)
    walk_stance_hip_torque = total_mass * g * 0.16 * 1.35  # effective moment arm ~0.16 m
    walk_stance_knee_torque = total_mass * g * 0.14 * 1.35
    walk_stance_ankle_torque = total_mass * g * 0.12 * 1.25

    def margin(req: float, joint: str) -> dict[str, float]:
        fam = jmap[joint]
        peak = fam["peak_torque_nm"]
        cont = fam["continuous_torque_nm"]
        # Motor phase current I = tau / (gear * kt_approx); estimate kt from winding R and continuous rating
        # I_phase ~ tau / (gear * 0.11)
        i_cont = cont / (fam["gear_ratio"] * 0.11)
        p_joule_cont = (i_cont ** 2) * fam["winding_resistance_ohm"] * 0.5
        dt_c = p_joule_cont * fam["thermal_resistance_c_w"]
        return {
            "required_nm": round(req, 2),
            "peak_limit_nm": peak,
            "continuous_limit_nm": cont,
            "peak_margin_x": round(peak / max(req, 1e-6), 2),
            "steady_temp_rise_c": round(dt_c, 1),
        }

    # Battery runtime at 1.0 m/s walking (~220 W mechanical + 90 W losses + 45 W avionics = 355 W)
    battery_wh = 48.0 * 12.0  # 576 Wh
    walking_power_w = 355.0
    standing_power_w = 115.0

    return {
        "total_mass_kg": round(total_mass, 3),
        "squat_knee": margin(knee_squat_torque, "left_knee_pitch"),
        "walk_hip_pitch": margin(walk_stance_hip_torque, "left_hip_pitch"),
        "walk_knee_pitch": margin(walk_stance_knee_torque, "left_knee_pitch"),
        "walk_ankle_pitch": margin(walk_stance_ankle_torque, "left_ankle_pitch"),
        "battery_wh": battery_wh,
        "estimated_walking_power_w": walking_power_w,
        "estimated_standing_power_w": standing_power_w,
        "walking_runtime_hours": round(battery_wh / walking_power_w, 2),
        "standing_runtime_hours": round(battery_wh / standing_power_w, 2),
    }


def export_hardware_artifacts(spec_path: Path = DEFAULT_SPEC_PATH) -> tuple[Path, Path, Path]:
    """Export hardware/bom.csv, hardware/bom.json, and hardware/power_budget.md."""
    spec = load_spec(spec_path)
    hw_dir = REPO_ROOT / "hardware"
    hw_dir.mkdir(parents=True, exist_ok=True)

    bom = build_bom(spec)
    bom_diy = build_bom(spec, tier="diy-cycloidal")
    total_cost = round(sum(r["subtotal_cost_usd"] for r in bom), 2)
    diy_cost = round(sum(r["subtotal_cost_usd"] for r in bom_diy), 2)
    budget = compute_power_and_thermal_budget(spec)

    csv_path = hw_dir / "bom.csv"
    fieldnames = list(bom[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bom)

    json_path = hw_dir / "bom.json"
    json_path.write_text(
        json.dumps(
            {
                "total_bom_cost_usd": total_cost,
                "diy_cycloidal_bom_cost_usd": diy_cost,
                "line_items": bom,
                "diy_cycloidal_items": bom_diy,
                "budget": budget,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    md_path = hw_dir / "power_budget.md"
    lines = [
        "# OpenBiped Power, Torque & Thermal Budget\n",
        f"- **Target Robot Mass:** {budget['total_mass_kg']} kg",
        f"- **System Bus Voltage:** {spec['robot']['bus_voltage_v']} V",
        f"- **Battery Pack:** {budget['battery_wh']} Wh (48V 12Ah 13S Li-Ion)",
        f"- **Estimated Standing Power:** {budget['estimated_standing_power_w']} W ({budget['standing_runtime_hours']} h runtime)",
        f"- **Estimated 1.0 m/s Walking Power:** {budget['estimated_walking_power_w']} W ({budget['walking_runtime_hours']} h runtime)",
        f"- **Estimated Prototype BOM Cost:** ${total_cost:,.2f}\n",
        "## Torque & Thermal Margins\n",
        "| Load Case | Required (N·m) | Peak Limit (N·m) | Cont. Limit (N·m) | Peak Margin | Cont. ΔT (°C) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("Deep Squat Knee", "squat_knee"),
        ("1.0 m/s Walk Hip Pitch", "walk_hip_pitch"),
        ("1.0 m/s Walk Knee Pitch", "walk_knee_pitch"),
        ("1.0 m/s Walk Ankle Pitch", "walk_ankle_pitch"),
    ]:
        m = budget[key]
        lines.append(
            f"| {label} | {m['required_nm']} | {m['peak_limit_nm']} | {m['continuous_limit_nm']} | {m['peak_margin_x']}x | +{m['steady_temp_rise_c']} °C |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


if __name__ == "__main__":
    c, j, m = export_hardware_artifacts()
    print(f"Exported BOM and budget: {c}, {j}, {m}")
