"""Parametric home 3D-printer STL generator for 1-component OB-QR-54 extension modules."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from cad.humanoid_cad import PrintPartSpec, obqr54_male_flange_profile_2d
from cad.stl_mesh import MeshAudit, TriangleMesh, audit_stl_file, circle_2d, rounded_rect_2d
from description.generator import REPO_ROOT


def generate_extension_stl_parts(out_dir: Path | None = None) -> tuple[list[PrintPartSpec], Path]:
    """Generate 1-component watertight <=210mm STLs for OB-QR-54 kitchen, cleaning & utility modules."""
    ext_dir = out_dir or (REPO_ROOT / "cad" / "stl" / "extensions")
    ext_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = out_dir.parent if out_dir is not None else (REPO_ROOT / "cad")
    specs_raw: list[dict[str, Any]] = []

    def _emit(
        pid: str,
        mesh: TriangleMesh,
        plate: int,
        material: str,
        walls: int,
        infill: int,
        orient: str,
        anneal: str,
        cots: list[str],
        notes: str,
    ) -> None:
        stl_path = ext_dir / f"{pid}.stl"
        rel_stl = str(stl_path.relative_to(REPO_ROOT)) if stl_path.is_relative_to(REPO_ROOT) else str(stl_path.relative_to(plan_dir))
        mesh.align_on_bed().to_binary_stl(stl_path, header_label=f"OpenBiped EXT {pid}")
        audit: MeshAudit = audit_stl_file(stl_path)
        audit.path = rel_stl
        assert audit.watertight and audit.connected_components == 1, f"Extension STL invalid: {stl_path} ({audit})"
        assert audit.fits_safe_envelope_210mm, f"Extension STL >210mm bed: {pid} -> {audit.bbox_size_mm}"
        specs_raw.append(
            {
                "part_id": pid,
                "stl_rel_path": rel_stl,
                "quantity_per_robot": 1,
                "plate_number": plate,
                "material": material,
                "nozzle_mm": 0.6 if "CF" in material or "PETG" in material else 0.4,
                "layer_height_mm": 0.24,
                "wall_loops": walls,
                "infill_pct": infill,
                "orientation": orient,
                "anneal_c_hours": anneal,
                "cots_hardware": cots,
                "notes": notes,
                "audit": asdict(audit),
            }
        )

    # 1. Kitchen Utensil Collet Coupler (OB-QR-54 male on -Y + tool collet tower on +Y front face, 1 component)
    k1_prof = obqr54_male_flange_profile_2d(flange_w=64.0, flange_t=10.0, front_stem_w=38.0, front_stem_l=42.0)
    k1_holes = [
        circle_2d(0.0, 31.0, 6.10, 24),  # Ø12.2mm commercial 304 stainless spatula/ladle/whisk shaft collet
        circle_2d(-22.0, 5.0, 2.15, 14),
        circle_2d(+22.0, 5.0, 2.15, 14),
    ]
    _emit(
        "ext_kitchen_utensil_coupler",
        TriangleMesh.extrude(k1_prof, 0.0, 48.0, holes=k1_holes),
        plate=101,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Side-printed along OB-QR-54 slide axis (zero overhangs, 1 component)",
        anneal="80 C / 4 h",
        cots=["Commercial 304/316 stainless spatula/ladle/whisk (Ø10-12mm shaft)", "2x food-grade silicone O-rings", "M4 thumbscrew"],
        notes="Tool ID 0x22: food contacts commercial 304SS utensil only; OB-QR-54 male rail unobstructed on -Y face.",
    )

    # 2. Kitchen Open Pan-Handle J-Hook Saddle (true open fork slot on +Y, male dovetail on -Y, 1 component)
    # Construct polygon with open J-hook handle slot (width 28mm) so skillet handles drop cleanly in!
    base_d = obqr54_male_flange_profile_2d(flange_w=64.0, flange_t=10.0, front_stem_w=0.0, front_stem_l=0.0)
    # Build continuous perimeter extending +Y fork arms around open center U-slot
    fork_pts = list(base_d[:5]) + [
        (32.0, 56.0),
        (14.0, 56.0),
        (14.0, 24.0),
        (-14.0, 24.0),
        (-14.0, 56.0),
        (-32.0, 56.0),
    ] + list(base_d[5:])
    _emit(
        "ext_kitchen_pan_hook",
        TriangleMesh.extrude(np.asarray(fork_pts, dtype=np.float64), 0.0, 44.0, holes=[circle_2d(-22.0, 5.0, 2.15, 14), circle_2d(+22.0, 5.0, 2.15, 14)]),
        plate=102,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Side-printed upright along insertion axis (open J-fork)",
        anneal="80 C / 4 h",
        cots=["High-temp silicone U-liner", "STM32G0B1 Tool-Tag PCB (CAN ID 0x23)"],
        notes="Tool ID 0x23: true open 28mm U-hook cradle for skillet/pot handles + unobstructed OB-QR-54 -Y dovetail.",
    )

    # 3. Active Cleaning Rotary Scrubber + Dorsal Squeegee Spine (male -Y dovetail, front pod +Y, 1 component)
    c1_prof = obqr54_male_flange_profile_2d(flange_w=72.0, flange_t=10.0, front_stem_w=68.0, front_stem_l=64.0)
    c1_holes = [
        circle_2d(0.0, 44.0, 18.2, 28),  # 12V 35W planetary gearmotor Ø36.4mm bore
        circle_2d(-24.0, 19.0, 5.0, 16),  # Detergent spray feed tube bore
        circle_2d(+24.0, 19.0, 6.0, 16),  # Dorsal TPU squeegee spline clamp pocket
    ]
    _emit(
        "ext_cleaning_rotary_scrubber",
        TriangleMesh.extrude(c1_prof, 0.0, 86.0, holes=c1_holes),
        plate=103,
        material="PA12-CF15",
        walls=5,
        infill=35,
        orient="Side-printed upright (dovetail -Y unobstructed, 1 component)",
        anneal="80 C / 4 h",
        cots=[
            "12V 35W 220RPM planetary gearmotor",
            "Ø90mm hook-and-loop brush pad",
            "160mm TPU-95A squeegee strip",
            "STM32G0B1 Tool-Tag PCB (CAN ID 0x24)",
        ],
        notes="Tool ID 0x24: TPS25982 6.0A eFuse 12V rotary scrubber + dorsal squeegee, single manifold shell.",
    )

    # 4. Forearm Load-Bypass Spray Bottle Collar (protects 12 Nm wrist pitch)
    collar = TriangleMesh.extrude(
        rounded_rect_2d(128.0, 86.0, r=12.0),
        0.0,
        46.0,
        holes=[
            circle_2d(-26.0, 0.0, 25.2, 30),  # Ø50.4mm forearm load-bypass collar
            circle_2d(+32.0, 0.0, 27.5, 30),  # 250mL HDPE spray bottle bore
        ],
    )
    _emit(
        "ext_cleaning_forearm_tank_collar",
        collar,
        plate=104,
        material="PETG-CF",
        walls=5,
        infill=30,
        orient="Flat XY",
        anneal="None",
        cots=["250mL HDPE cleaner bottle", "12V peristaltic pump", "2x M4x20 clamp screws"],
        notes="Anchors fluid bottle mass cleanly onto Ø50mm forearm bypass collar instead of wrist actuator.",
    )

    # 5. Household Utility Caddy Basket with External Rear Ø50.4mm Forearm Bypass Apron (solid closed floor!)
    caddy_outer = np.array(
        [
            [-42.0, -98.0],
            [+42.0, -98.0],
            [+42.0, -34.0],
            [+97.0, -34.0],
            [+97.0, +90.0],
            [-97.0, +90.0],
            [-97.0, -34.0],
            [-42.0, -34.0],
        ],
        dtype=np.float64,
    )
    basket_cavity = np.array(
        [
            [-91.0, -28.0],
            [+91.0, -28.0],
            [+91.0, +84.0],
            [-91.0, +84.0],
        ],
        dtype=np.float64,
    )
    rear_apron = np.array(
        [
            [-42.0, -98.0],
            [+42.0, -98.0],
            [+42.0, -34.0],
            [-42.0, -34.0],
        ],
        dtype=np.float64,
    )
    caddy = TriangleMesh.extrude_regions(
        caddy_outer,
        sub_regions=[
            (basket_cavity, 8.0),  # 8mm solid closed basket floor (Y=-28..+84)
            (rear_apron, 24.0),  # 24mm rear cantilevered forearm yoke collar apron (Y=-98..-34)
            (circle_2d(-50.0, +8.0, 4.0, 14), 0.0),  # Small Ø8mm basket rinse/drain vents
            (circle_2d(+50.0, +8.0, 4.0, 14), 0.0),
            (circle_2d(-50.0, +56.0, 4.0, 14), 0.0),
            (circle_2d(+50.0, +56.0, 4.0, 14), 0.0),
            (circle_2d(0.0, -66.0, 25.2, 26), 0.0),  # External Ø50.4mm forearm bypass yoke (ZERO basket floor hole!)
            (circle_2d(-34.0, -66.0, 2.2, 12), 0.0),  # M4 OB-QR-54 anti-rotation coupler bolts
            (circle_2d(+34.0, -66.0, 2.2, 12), 0.0),
        ],
        default_z=106.0,
        z0=0.0,
    )
    _emit(
        "ext_utility_caddy_basket",
        caddy,
        plate=105,
        material="PETG",
        walls=5,
        infill=25,
        orient="Upright XY (194x188x106mm, closed tray floor + rear Ø50.4mm external forearm yoke apron)",
        anneal="None",
        cots=["Ø50mm forearm saddle clamp strap", "STM32G0B1 Tool-Tag PCB (CAN ID 0x25)"],
        notes="Tool ID 0x25: 1.5kg rated basket with closed floor & external rear Ø50.4mm forearm load-bypass apron.",
    )

    specs = [PrintPartSpec(**item) for item in specs_raw]
    plan = {
        "coupler_standard": "OB-QR-54 (60-deg positive undercut V-dovetail + XT30PB(2+2) SELV + CAN-FD Tool-Tag)",
        "unique_stl_files": len(specs),
        "all_watertight": all(s.audit["watertight"] for s in specs),
        "all_watertight_1comp": all(s.audit["watertight"] and s.audit["connected_components"] == 1 for s in specs),
        "all_fit_210mm_home_bed": all(s.audit["fits_safe_envelope_210mm"] for s in specs),
        "modules": [asdict(s) for s in specs],
    }
    expected_stls = {f"{s.part_id}.stl" for s in specs}
    for old_stl in ext_dir.glob("*.stl"):
        if old_stl.name not in expected_stls:
            old_stl.unlink()

    plan_path = plan_dir / "extensions_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return specs, plan_path


if __name__ == "__main__":
    ext_parts, ext_plan = generate_extension_stl_parts()
    print(f"Generated {len(ext_parts)} 1-component watertight extension STLs -> {ext_plan}")
