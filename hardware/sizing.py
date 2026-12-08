"""Parametric BOM generator and power/torque/thermal budget calculator."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, load_spec


def build_bom(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build complete Bill of Materials from robot_spec.yaml."""
    families = spec["actuator_families"]
    rows: list[dict[str, Any]] = []

    for j in spec["joints"]:
        fam = families[j["family"]]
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

    non_actuator_parts = [
        ("Electronics", "CAN-FD Dual-Channel Motor Driver (48V 100A)", None, len(spec["joints"]), 0.045, 42.0),
        ("Electronics", "Onboard Compute (ARM64 8-core NPU / Jetson-class)", None, 1, 0.250, 299.0),
        ("Electronics", "CAN-FD USB/PCIe Dual-Bus Adapter", None, 2, 0.060, 75.0),
        ("Sensors", "Industrial 6-Axis IMU (SPI/UART 1kHz)", None, 1, 0.025, 65.0),
        ("Sensors", "Foot Force/Contact Sensor Array (4-point FSR/Loadcell)", None, 2, 0.080, 55.0),
        ("Power", "48V 12Ah 13S Li-Ion Smart Battery Pack + BMS (576 Wh)", None, 1, 2.650, 340.0),
        ("Power", "48V Main Contactor + Hardware E-Stop Relay + DC-DC (24V/12V/5V)", None, 1, 0.280, 95.0),
        ("Structure", "CNC 7075-T6 Aluminum + Carbon-Fiber Frame Kit", None, 1, 14.200, 980.0),
        ("Wiring", "High-Flex Silicone Power + Twisted CAN-FD Harness", None, 1, 0.650, 120.0),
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
    total_cost = round(sum(r["subtotal_cost_usd"] for r in bom), 2)
    budget = compute_power_and_thermal_budget(spec)

    csv_path = hw_dir / "bom.csv"
    fieldnames = list(bom[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bom)

    json_path = hw_dir / "bom.json"
    json_path.write_text(
        json.dumps({"total_bom_cost_usd": total_cost, "line_items": bom, "budget": budget}, indent=2) + "\n",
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
