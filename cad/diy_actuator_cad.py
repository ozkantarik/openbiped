"""DIY 3D-printable <10:1 Cycloidal QDD Actuator CAD (OB-CYC-8308 & OB-CYC-5010, inspired by Berkeley Lite / Bruton / OpenQDD)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cad.humanoid_cad import PrintPartSpec
from cad.stl_mesh import TriangleMesh, audit_stl_file, circle_2d
from description.generator import REPO_ROOT


def cycloidal_disc_profile_2d(
    pin_circle_r_mm: float,
    pin_radius_mm: float,
    eccentricity_mm: float,
    num_ring_pins: int,
    segments: int = 180,
) -> np.ndarray:
    """Compute smooth non-cusping epitrochoid/hypotrochoid cycloidal rotor disc profile (ratio = N-1 : 1)."""
    t = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    n = float(num_ring_pins)
    r = float(pin_circle_r_mm)
    rr = float(pin_radius_mm)
    e = float(eccentricity_mm)
    psi = np.arctan2(np.sin((1.0 - n) * t), (r / (e * n)) - np.cos((1.0 - n) * t))
    x = r * np.cos(t) - rr * np.cos(t + psi) - e * np.cos(n * t)
    y = r * np.sin(t) - rr * np.sin(t + psi) - e * np.sin(n * t)
    return np.column_stack([x, y])


def _ring_pin_housing_inner_2d(pin_circle_r_mm: float, pin_radius_mm: float, num_ring_pins: int) -> np.ndarray:
    """Single smooth scalloped inner bore with N semicircular cradles holding hardened steel ring pins."""
    r_wall = pin_circle_r_mm - 0.15 * pin_radius_mm  # pins protrude inward to engage cycloid lobes cleanly
    pts: list[tuple[float, float]] = []
    for k in range(num_ring_pins):
        a_pin = 2.0 * math.pi * k / num_ring_pins
        px = pin_circle_r_mm * math.cos(a_pin)
        py = pin_circle_r_mm * math.sin(a_pin)
        # Cradle pocket outward into housing (+radial direction around pin center)
        for s in np.linspace(-0.42 * math.pi, +0.42 * math.pi, 7):
            pts.append((px + (pin_radius_mm + 0.12) * math.cos(a_pin + s), py + (pin_radius_mm + 0.12) * math.sin(a_pin + s)))
        a_next = 2.0 * math.pi * (k + 0.65) / num_ring_pins
        pts.append((r_wall * math.cos(a_next), r_wall * math.sin(a_next)))
    return np.asarray(pts, dtype=np.float64)


def generate_diy_cycloidal_actuator_stls(out_dir: Path | None = None) -> tuple[list[PrintPartSpec], Path]:
    """Export 1-component watertight <=210mm DIY cycloidal gearbox STLs & assembly plan."""
    cyc_dir = out_dir or (REPO_ROOT / "cad" / "stl" / "diy_actuators")
    cyc_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = out_dir.parent if out_dir is not None else (REPO_ROOT / "cad")
    specs_raw: list[dict[str, Any]] = []

    def _emit(
        pid: str,
        mesh: TriangleMesh,
        qty: int,
        plate: int,
        material: str,
        cots: list[str],
        notes: str,
    ) -> None:
        p = cyc_dir / f"{pid}.stl"
        rel = str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p.relative_to(plan_dir))
        mesh.align_on_bed().to_binary_stl(p, header_label=f"OpenBiped DIY CYC {pid}")
        a = audit_stl_file(p)
        a.path = rel
        assert a.watertight and a.connected_components == 1, f"DIY actuator STL invalid: {p} ({a})"
        assert a.fits_safe_envelope_210mm, f"DIY actuator STL >210mm: {pid}"
        specs_raw.append(
            {
                "part_id": pid,
                "stl_rel_path": rel,
                "quantity_per_robot": qty,
                "plate_number": plate,
                "material": material,
                "nozzle_mm": 0.4,
                "layer_height_mm": 0.16,
                "wall_loops": 6,
                "infill_pct": 100,
                "orientation": "Flat XY (0.16mm fine tooth profile)",
                "anneal_c_hours": "80 C / 4 h",
                "cots_hardware": cots,
                "notes": notes,
                "audit": asdict(a),
            }
        )

    # 1. OB-CYC-8308 (10:1 Leg/Waist High-Torque Cycloidal Drive — 11 pins, 10 lobes, EaglePower 8308 class)
    disc_8308_holes = [circle_2d(0.0, 0.0, 12.05, 28)] + [
        circle_2d(23.0 * math.cos(2 * math.pi * i / 6), 23.0 * math.sin(2 * math.pi * i / 6), 4.60, 16) for i in range(6)
    ]
    _emit(
        "ob_cyc_8308_disc_10to1",
        TriangleMesh.extrude(cycloidal_disc_profile_2d(42.0, 3.0, 1.6, 11), 0.0, 8.0, holes=disc_8308_holes),
        qty=24,  # 2 opposing discs (180-deg out of phase) x 12 heavy joints
        plate=201,
        material="PA12-CF15",
        cots=["EaglePower 8308 BLDC outrunner", "6802/6803 eccentric cam bearings", "6x Ø9mm output pin rollers"],
        notes="OB-CYC-8308 dual-offset 10:1 cycloidal rotor disc (~$95/joint total DIY cost vs $185 QDD).",
    )

    h83_outer = circle_2d(0.0, 0.0, 56.0, 48)
    h83_inner = _ring_pin_housing_inner_2d(42.0, 3.0, 11)
    h83_bolts = [circle_2d(50.5 * math.cos(2 * math.pi * i / 6 + 0.25), 50.5 * math.sin(2 * math.pi * i / 6 + 0.25), 2.15, 12) for i in range(6)]
    _emit(
        "ob_cyc_8308_ring_housing",
        TriangleMesh.extrude(h83_outer, 0.0, 22.0, holes=[h83_inner] + h83_bolts),
        qty=12,
        plate=202,
        material="PA12-CF15",
        cots=["11x Ø6x20mm hardened ISO 8734 dowel ring pins", "6x M4x30 DIN 912 chassis bolts"],
        notes="Scalloped 11-pin cycloidal stator ring housing mating EaglePower 8308 & OpenBiped clevises.",
    )

    # 2. OB-CYC-5010 (8:1 Compact Arm/Ankle Cycloidal Drive — 9 pins, 8 lobes, 5010 360KV outrunner)
    disc_5010_holes = [circle_2d(0.0, 0.0, 8.05, 24)] + [
        circle_2d(16.5 * math.cos(2 * math.pi * i / 6), 16.5 * math.sin(2 * math.pi * i / 6), 3.10, 14) for i in range(6)
    ]
    _emit(
        "ob_cyc_5010_disc_8to1",
        TriangleMesh.extrude(cycloidal_disc_profile_2d(29.0, 2.0, 1.2, 9), 0.0, 6.0, holes=disc_5010_holes),
        qty=32,  # 2 opposing discs x 16 medium/small joints
        plate=203,
        material="PA12-CF15",
        cots=["Tarot/5010 360KV BLDC outrunner (~$18)", "688/6800 bearings", "6x Ø6mm output pins"],
        notes="OB-CYC-5010 compact 8:1 cycloidal rotor disc (<$48/joint arm & ankle drive).",
    )

    h50_outer = circle_2d(0.0, 0.0, 39.0, 42)
    h50_inner = _ring_pin_housing_inner_2d(29.0, 2.0, 9)
    h50_bolts = [circle_2d(34.8 * math.cos(2 * math.pi * i / 6 + 0.30), 34.8 * math.sin(2 * math.pi * i / 6 + 0.30), 1.70, 12) for i in range(6)]
    _emit(
        "ob_cyc_5010_ring_housing",
        TriangleMesh.extrude(h50_outer, 0.0, 18.0, holes=[h50_inner] + h50_bolts),
        qty=16,
        plate=204,
        material="PA12-CF15",
        cots=["9x Ø4x16mm hardened steel dowel ring pins", "6x M3x25 chassis screws"],
        notes="Compact 9-pin cycloidal stator housing for 5010 arm, wrist & ankle-roll joints.",
    )

    specs = [PrintPartSpec(**s) for s in specs_raw]
    expected = {f"{s.part_id}.stl" for s in specs}
    for old in cyc_dir.glob("*.stl"):
        if old.name not in expected:
            old.unlink()

    plan = {
        "tier": "diy-cycloidal",
        "inspiration": "Berkeley Humanoid Lite M6C12/5010 + Bruton Cycloidal + OpenQDD",
        "unique_stl_files": len(specs),
        "all_watertight_1comp": all(s.audit["watertight"] and s.audit["connected_components"] == 1 for s in specs),
        "all_fit_210mm_home_bed": all(s.audit["fits_safe_envelope_210mm"] for s in specs),
        "actuators": [asdict(s) for s in specs],
    }
    plan_p = plan_dir / "diy_actuators_plan.json"
    plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return specs, plan_p
