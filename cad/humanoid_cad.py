"""Parametric home 3D-printer STL generator & multi-plate manufacturing plan driven by config/robot_spec.yaml."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cad.stl_mesh import (
    MeshAudit,
    TriangleMesh,
    audit_stl_file,
    circle_2d,
    rounded_rect_2d,
)
from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, load_spec

# Standardized OB-QR-54 conical 60-deg dovetail geometry constants (mm)
OBQR54_MALE_TIP_W_MM = 33.0
OBQR54_MALE_NECK_W_MM = 21.6
OBQR54_DOVETAIL_DEPTH_MM = 10.0
OBQR54_FDM_CLEARANCE_SIDE_MM = 0.35


@dataclass
class PrintPartSpec:
    """BOM, slicer profile & print-bed metadata for one 3D-printed OpenBiped structural part."""

    part_id: str
    stl_rel_path: str
    quantity_per_robot: int
    plate_number: int
    material: str
    nozzle_mm: float
    layer_height_mm: float
    wall_loops: int
    infill_pct: int
    orientation: str
    anneal_c_hours: str
    cots_hardware: list[str]
    notes: str
    audit: dict[str, Any]


def _dovetail_receiver_block(
    outer_w: float = 78.0,
    outer_h: float = 64.0,
    thick: float = 36.0,
    slot_depth: float = 10.5,
) -> TriangleMesh:
    """Create 1-component watertight OB-QR-54 female mount with 60-deg undercut, 8mm backstop & 8.2mm M8 slot."""
    hw = 0.5 * outer_w
    hh = 0.5 * outer_h
    dx_male = OBQR54_DOVETAIL_DEPTH_MM / math.tan(math.radians(60.0))  # 5.7735mm
    h_mouth_l = 0.5 * OBQR54_MALE_TIP_W_MM - dx_male + OBQR54_FDM_CLEARANCE_SIDE_MM  # exact 0.35mm/side mouth clearance!
    dx_slot = slot_depth / math.tan(math.radians(60.0))
    h_floor = h_mouth_l + dx_slot  # exact 60.0-deg angle across full 10.5mm pocket -> uniform 0.35mm/side clearance!
    h_mouth_r = h_mouth_l + 1.5  # +1.5mm asymmetric poka-yoke step

    # Radial 8.2mm-wide M8x1.0 spring plunger slot through +X cheek (leaves reinforced >=2.0mm front lip!)
    y_p0, y_p1 = hh - 10.2, hh - 2.0  # 21.8..30.0 -> 8.2mm slot width + 2.0mm solid front cheek!
    t0 = (hh - y_p0) / slot_depth
    t1 = (hh - y_p1) / slot_depth
    x_w0 = h_mouth_r + ((h_floor + 1.5) - h_mouth_r) * t0
    x_w1 = h_mouth_r + ((h_floor + 1.5) - h_mouth_r) * t1

    outer = np.array(
        [
            [-hw, -hh],
            [+hw, -hh],
            [+hw, y_p0],
            [+hw, y_p1],
            [+hw, +hh],
            [+h_mouth_r, +hh],
            [-h_mouth_l, +hh],
            [-hw, +hh],
        ],
        dtype=np.float64,
    )
    dovetail_pocket = np.array(
        [
            [-h_mouth_l, +hh],
            [-h_floor, +hh - slot_depth],
            [+h_floor + 1.5, +hh - slot_depth],
            [x_w0, y_p0],
            [x_w1, y_p1],
            [+h_mouth_r, +hh],
        ],
        dtype=np.float64,
    )
    radial_plunger_slot = np.array(
        [
            [x_w0, y_p0],
            [+hw, y_p0],
            [+hw, y_p1],
            [x_w1, y_p1],
        ],
        dtype=np.float64,
    )
    sub_regions: list[tuple[np.ndarray, float]] = [
        (dovetail_pocket, 8.0),  # 8.0mm solid rear hard backstop at Z=0..8; pocket Z=8..36!
        (radial_plunger_slot, 20.0),  # Radial M8x1.0 spring plunger slot intersecting male dovetail cheek!
        (circle_2d(-28.0, -14.0, 2.15, 16), 0.0),
        (circle_2d(+28.0, -14.0, 2.15, 16), 0.0),
        (circle_2d(-28.0, +10.0, 2.15, 16), 0.0),
        (circle_2d(+28.0, +10.0, 2.15, 16), 0.0),
        (circle_2d(0.0, -16.0, 6.2, 24), 0.0),
    ]
    return TriangleMesh.extrude_regions(outer, sub_regions, default_z=thick, z0=0.0).align_on_bed()


def obqr54_male_flange_profile_2d(
    flange_w: float = 64.0,
    flange_t: float = 10.0,
    front_stem_w: float = 0.0,
    front_stem_l: float = 0.0,
) -> np.ndarray:
    """Return single 2D cross-section of OB-QR-54 male dovetail (-Y) + backing flange + front extension neck (+Y).

    Extruded vertically along insertion axis Z so connected_components == 1, ZERO overhangs & ZERO support needed!
    """
    hw_f = 0.5 * flange_w
    ht_tip = 0.5 * OBQR54_MALE_TIP_W_MM  # 16.5 mm -> total 33.0 mm
    dx = OBQR54_DOVETAIL_DEPTH_MM / math.tan(math.radians(60.0))  # ~5.77 mm
    hn_l = ht_tip - dx  # ~10.73 mm (narrow neck)
    hn_r = ht_tip - dx + 1.5  # asymmetric poka-yoke step
    d = OBQR54_DOVETAIL_DEPTH_MM

    pts: list[tuple[float, float]] = [
        (-ht_tip, -d),
        (+ht_tip + 1.5, -d),
        (+hn_r, 0.0),
        (+hw_f, 0.0),
        (+hw_f, flange_t),
    ]
    if front_stem_w > 0.0 and front_stem_l > 0.0:
        hs = 0.5 * front_stem_w
        pts.extend(
            [
                (+hs, flange_t),
                (+hs, flange_t + front_stem_l),
                (-hs, flange_t + front_stem_l),
                (-hs, flange_t),
            ]
        )
    pts.extend([(-hw_f, flange_t), (-hw_f, 0.0), (-hn_l, 0.0)])
    return np.asarray(pts, dtype=np.float64)


def _bolted_cf_clamp_half(
    outer_x: float,
    outer_y: float,
    half_thick: float,
    r_bore: float,
    tube_ys: list[float],
    bolt_xs: list[float],
    bolt_ys: list[float],
) -> TriangleMesh:
    """Bolted clamshell half-clamp milled from Z=half_thick with perpendicular M4 holes matching clevis."""
    hx, hy = 0.5 * outer_x, 0.5 * outer_y
    pts_outer: list[tuple[float, float]] = [(-hx, -hy), (+hx, -hy)]
    for ty in sorted(tube_ys):
        pts_outer.append((+hx, ty - r_bore))
        pts_outer.append((+hx, ty + r_bore))
    pts_outer.extend([(+hx, +hy), (-hx, +hy)])
    for ty in reversed(sorted(tube_ys)):
        pts_outer.append((-hx, ty + r_bore))
        pts_outer.append((-hx, ty - r_bore))

    sub: list[tuple[np.ndarray, float]] = []
    for ty in tube_ys:
        ch = np.array(
            [[-hx, ty - r_bore], [+hx, ty - r_bore], [+hx, ty + r_bore], [-hx, ty + r_bore]],
            dtype=np.float64,
        )
        sub.append((ch, half_thick - r_bore + 0.4))  # +0.4mm/half pinch relief ensures true preload clamping!
    for bx in bolt_xs:
        for by in bolt_ys:
            sub.append((circle_2d(bx, by, 2.15, 14), 0.0))
    return TriangleMesh.extrude_regions(np.asarray(pts_outer, dtype=np.float64), sub, default_z=half_thick, z0=0.0)


def generate_humanoid_stl_parts(
    out_dir: Path | None = None,
    spec_path: Path = DEFAULT_SPEC_PATH,
) -> tuple[list[PrintPartSpec], Path]:
    """Generate 1-component watertight <=210mm STL parts & print/assembly plan from config/robot_spec.yaml."""
    spec = load_spec(spec_path)
    dims = spec["dimensions"]
    cad_dir = out_dir or (REPO_ROOT / "cad" / "stl" / "humanoid")
    cad_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = out_dir.parent if out_dir is not None else (REPO_ROOT / "cad")

    pelvis_x = dims["pelvis_size_xyz_m"][0] * 1000.0  # 140 mm
    hip_y = dims["hip_offset_y_m"] * 1000.0  # exact 105.0 mm from robot_spec.yaml!
    torso_x, torso_y, torso_z = [v * 1000.0 for v in dims["torso_size_xyz_m"]]  # 160, 260, 320
    foot_l = dims["foot_length_m"] * 1000.0  # 210 mm
    foot_w = dims["foot_width_m"] * 1000.0  # 95 mm
    thigh_r = dims["thigh_radius_m"] * 1000.0  # 48 mm
    shin_r = dims["shin_radius_m"] * 1000.0  # 38 mm

    specs_raw: list[dict[str, Any]] = []

    def _emit(
        pid: str,
        mesh: TriangleMesh,
        qty: int,
        plate: int,
        material: str,
        walls: int,
        infill: int,
        orient: str,
        anneal: str,
        cots: list[str],
        notes: str,
    ) -> None:
        stl_path = cad_dir / f"{pid}.stl"
        rel_stl = str(stl_path.relative_to(REPO_ROOT)) if stl_path.is_relative_to(REPO_ROOT) else str(stl_path.relative_to(plan_dir))
        m_bed = mesh.align_on_bed()
        m_bed.to_binary_stl(stl_path, header_label=f"OpenBiped {pid} | {material}")
        audit: MeshAudit = audit_stl_file(stl_path)
        audit.path = rel_stl
        assert audit.watertight and audit.connected_components == 1, f"STL topology invalid: {stl_path} ({audit})"
        assert audit.fits_safe_envelope_210mm, f"STL > 210x210x205mm safe envelope: {pid} -> {audit.bbox_size_mm}"
        specs_raw.append(
            {
                "part_id": pid,
                "stl_rel_path": rel_stl,
                "quantity_per_robot": qty,
                "plate_number": plate,
                "material": material,
                "nozzle_mm": 0.6 if "CF" in material or "PETG" in material else 0.4,
                "layer_height_mm": 0.24 if "CF" in material or "PETG" in material else 0.20,
                "wall_loops": walls,
                "infill_pct": infill,
                "orientation": orient,
                "anneal_c_hours": anneal,
                "cots_hardware": cots,
                "notes": notes,
                "audit": asdict(audit),
            }
        )

    # 1. Symmetric Bolted 2-Half Pelvis: midline Y=-74 splits a central F6808 waist_yaw bore + ±105.0mm hip_yaw bores!
    hx_p, hy_p, r_cp = 0.5 * pelvis_x, 74.0, 14.0
    w_r = 26.05
    p_pts: list[tuple[float, float]] = [(-hx_p + r_cp, -hy_p), (-w_r, -hy_p)]
    for ang in np.linspace(math.pi, 0.0, 25)[1:-1]:
        p_pts.append((w_r * math.cos(ang), -hy_p + w_r * math.sin(ang)))
    p_pts.append((+w_r, -hy_p))
    for ox, oy, a0 in [
        (hx_p - r_cp, -hy_p + r_cp, 1.5 * math.pi),
        (hx_p - r_cp, +hy_p - r_cp, 0.0),
        (-hx_p + r_cp, +hy_p - r_cp, 0.5 * math.pi),
        (-hx_p + r_cp, -hy_p + r_cp, math.pi),
    ]:
        for k in range(6):
            a = a0 + (0.5 * math.pi) * k / 6
            p_pts.append((ox + r_cp * math.cos(a), oy + r_cp * math.sin(a)))
    pelvis_half_outer = np.asarray(p_pts, dtype=np.float64)
    # Center of hip_yaw at +31mm gives 74 + 31 = exact 105.0mm from midline waist_yaw (0, -74)!
    pelvis_half_holes = [
        circle_2d(0.0, +31.0, 26.05, 36),  # exact hip_yaw @ Y=±105.0mm F6808-2RS (52.1mm)!
        circle_2d(-48.0, -56.0, 2.65, 14),  # M5 Gr12.9 midline splice bolts flanking central F6808 waist saddle
        circle_2d(+48.0, -56.0, 2.65, 14),
        circle_2d(-48.0, -30.0, 2.65, 14),
        circle_2d(+48.0, -30.0, 2.65, 14),
        circle_2d(-36.0, +31.0, 2.15, 14),  # QDD_MEDIUM stator flange holes
        circle_2d(+36.0, +31.0, 2.15, 14),
        circle_2d(-36.0, -6.0, 2.00, 12),  # 1 kHz IMU Ruthex M3 insert hole
        circle_2d(+36.0, -6.0, 2.00, 12),
    ]
    pelvis_half = TriangleMesh.extrude(pelvis_half_outer, 0.0, 42.0, holes=pelvis_half_holes)
    _emit(
        "pelvis_half_shell",
        pelvis_half,
        qty=2,
        plate=1,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Flat XY (two halves clamp central Ø52.1mm F6808 waist_yaw & ±105.0mm hip_yaw)",
        anneal="80 C / 4 h",
        cots=["1x 136x250x3mm 6061-T6 Al splice plate", "3x F6808-2RS bearings", "8x M5x50 Gr12.9 bolts"],
        notes=f"Split bolted pelvis clamping central F6808 waist_yaw & hip_offset_y={hip_y:.1f}mm F6808 bores.",
    )

    # 2. Orthogonal Thigh Bearing Clevis + Coaxial Bolted CF Clamps (exact 22x42.5mm M4 alignment)
    thigh_clevis_holes = [
        circle_2d(+38.0, 0.0, 26.05, 36),  # hip_pitch / knee_pitch F6808-2RS bore
        circle_2d(-10.0, 0.0, 6.5, 20),  # Truss cutout (>2.85mm to +2.0 stator bolt, >5.35mm to -24.0 bolt)
        # 6x QDD_LARGE stator bolt PCD (r=36mm around bearing center +38,0)
        circle_2d(+38.0 + 36.0, 0.0, 2.65, 12),
        circle_2d(+38.0 + 18.0, +31.18, 2.65, 12),
        circle_2d(+38.0 + 18.0, -31.18, 2.65, 12),
        circle_2d(+38.0 - 18.0, +31.18, 2.65, 12),
        circle_2d(+38.0 - 18.0, -31.18, 2.65, 12),
        circle_2d(+38.0 - 36.0, 0.0, 2.65, 12),
        circle_2d(+38.0, +40.0, 2.02, 12),  # 2x ISO 8734 Ø4mm dowel pins
        circle_2d(+38.0, -40.0, 2.02, 12),
        circle_2d(-46.0, -42.5, 2.15, 14),  # Exact 22x42.5mm coaxial M4 pattern matching thigh_cf_clamp_block!
        circle_2d(-46.0, 0.0, 2.15, 14),
        circle_2d(-46.0, +42.5, 2.15, 14),
        circle_2d(-24.0, -42.5, 2.15, 14),
        circle_2d(-24.0, 0.0, 2.15, 14),
        circle_2d(-24.0, +42.5, 2.15, 14),
    ]
    thigh_clevis = TriangleMesh.extrude(rounded_rect_2d(160.0, min(96.0, 2.0 * thigh_r), r=14.0), 0.0, 36.0, holes=thigh_clevis_holes)
    _emit(
        "thigh_bearing_clevis",
        thigh_clevis,
        qty=4,
        plate=2,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Side-lying XY (continuous filament loops around F6808 bore)",
        anneal="80 C / 4 h",
        cots=["1x F6808-2RS", "6x M5x25 Gr12.9", "2x ISO 8734 Ø4mm pins"],
        notes="QDD_LARGE 100Nm bearing clevis sharing exact 22x42.5mm M4 pattern coaxially with thigh CF clamp.",
    )

    thigh_cf_clamp = _bolted_cf_clamp_half(46.0, 96.0, 20.0, 10.10, [-28.0, +28.0], [-11.0, +11.0], [-42.5, 0.0, +42.5])
    _emit(
        "thigh_cf_clamp_block",
        thigh_cf_clamp,
        qty=8,
        plate=3,
        material="PA12-CF15",
        walls=6,
        infill=45,
        orient="Flat XY clamshell half (clamps Ø20.2mm CF tubes perpendicularly via coaxial Z M4 bolts)",
        anneal="80 C / 4 h",
        cots=["2x Ø20x16x280mm 3K CF tubes per leg", "6x M4x85 Gr12.9 clamp/clevis bolts + Nyloc"],
        notes="Bolted half-clamshell clamping twin Ø20.2mm CF tubes with zero-offset coaxial clevis M4 holes.",
    )

    # Pure-FDM CF-tubeless fallback thigh halves (192x76x36 mm with 50mm tongue-in-clevis lap joint)
    scarf_holes = [
        circle_2d(-64.0, 0.0, 26.05, 32),
        circle_2d(+62.0, -20.0, 2.15, 14),
        circle_2d(+62.0, +20.0, 2.15, 14),
        circle_2d(+80.0, -20.0, 2.15, 14),
        circle_2d(+80.0, +20.0, 2.15, 14),
        circle_2d(0.0, 0.0, 16.0, 20),
    ]
    _emit(
        "thigh_scarf_spar_fdm_fallback",
        TriangleMesh.extrude(rounded_rect_2d(192.0, 76.0, r=10.0), 0.0, 36.0, holes=scarf_holes),
        qty=4,
        plate=4,
        material="PET-CF17",
        walls=6,
        infill=40,
        orient="Side-lying XY",
        anneal="80 C / 4 h",
        cots=["4x M4x65 Gr12.9 bolts + Ø6x4mm flanged brass bushings per leg"],
        notes="Optional zero-CF-tube 50mm double-shear scarf-jointed ribbed box spar (~55 Nm rated).",
    )

    # 3. Shin Bearing Clevis + Perpendicular Split CF Clamps (twin Ø16x12mm @ ±23mm)
    shin_clevis_holes = [
        circle_2d(+36.0, 0.0, 26.05, 32),  # F6808 knee / ankle pitch
        circle_2d(-6.0, 0.0, 9.5, 18),  # >= 6.4mm web around bore
        circle_2d(-42.0, -36.0, 2.15, 14),  # M4 thru-bolts strictly outside twin Ø16.2mm tubes (|Y| in [14.9,31.1])!
        circle_2d(-42.0, 0.0, 2.15, 14),
        circle_2d(-42.0, +36.0, 2.15, 14),
        circle_2d(-26.0, -36.0, 2.15, 14),
        circle_2d(-26.0, 0.0, 2.15, 14),
        circle_2d(-26.0, +36.0, 2.15, 14),
    ]
    _emit(
        "shin_bearing_clevis",
        TriangleMesh.extrude(rounded_rect_2d(140.0, min(82.0, 2.0 * shin_r + 6.0), r=12.0), 0.0, 34.0, holes=shin_clevis_holes),
        qty=4,
        plate=5,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Side-lying sagittal",
        anneal="80 C / 4 h",
        cots=["F6808-2RS", "6x M4x80 Gr12.9 bolts + Nyloc"],
        notes="Shin proximal/distal bearing clevis mating 90-deg to shin_cf_clamp_block.",
    )

    shin_cf_clamp = _bolted_cf_clamp_half(40.0, 82.0, 18.0, 8.10, [-23.0, +23.0], [-8.0, +8.0], [-36.0, 0.0, +36.0])
    _emit(
        "shin_cf_clamp_block",
        shin_cf_clamp,
        qty=8,
        plate=6,
        material="PA12-CF15",
        walls=6,
        infill=45,
        orient="Flat XY clamshell half (clamps Ø16.2mm CF tubes coaxially with shin clevis M4s)",
        anneal="80 C / 4 h",
        cots=["2x Ø16x12x270mm 3K CF tubes per leg", "6x M4x80 Gr12.9 bolts + Nyloc"],
        notes="Bolted half-clamshell clamping twin Ø16.2mm shin CF tubes coaxially with clevis.",
    )

    # 4. Foot Rigid Sole (210x106x14mm -> >=8mm corner wall around ±88.2/±39.9 loadcells) + Vertical Ankle Roll Clevis + TPU Pads
    px = 0.42 * foot_l  # 88.2 mm exact match to generator.py!
    py = 0.42 * foot_w  # 39.9 mm exact match to generator.py!
    foot_holes = [
        circle_2d(-px, -py, 4.20, 18),  # 4-point loadcell/TPU M8 stud mount (>=8.9mm corner rim in 106mm width!)
        circle_2d(-px, +py, 4.20, 18),
        circle_2d(+px, -py, 4.20, 18),
        circle_2d(+px, +py, 4.20, 18),
        circle_2d(-34.0, -24.0, 2.25, 14),  # 4x M4 thru-bolts into vertical ankle_roll_clevis
        circle_2d(-34.0, +24.0, 2.25, 14),
        circle_2d(-6.0, -24.0, 2.25, 14),
        circle_2d(-6.0, +24.0, 2.25, 14),
        circle_2d(+36.0, 0.0, 14.0, 20),  # forefoot lightening pocket
    ]
    _emit(
        "foot_rigid_sole",
        TriangleMesh.extrude(rounded_rect_2d(foot_l, 106.0, r=10.0), 0.0, 14.0, holes=foot_holes),
        qty=2,
        plate=7,
        material="PA12-CF15",
        walls=6,
        infill=45,
        orient="Flat XY (210x106mm, >=8.9mm rim around ±88.2/±39.9 loadcells)",
        anneal="80 C / 4 h",
        cots=["4x half-bridge 50kg loadcell pads @ ±88.2, ±39.9mm"],
        notes="Reinforced foot sole bolting flat under vertical ankle_roll_clevis.",
    )

    # Vertical ankle_roll_clevis with real 7.4mm captive M4 hex-nut T-slots matching foot_rigid_sole Y=±24mm!
    ankle_outer = np.array(
        [
            [-34.0, -39.0],
            [-26.2, -39.0],
            [-26.2, -33.5],
            [-27.7, -33.5],
            [-27.7, -28.5],
            [-20.3, -28.5],
            [-20.3, -33.5],
            [-21.8, -33.5],
            [-21.8, -39.0],
            [+21.8, -39.0],
            [+21.8, -33.5],
            [+20.3, -33.5],
            [+20.3, -28.5],
            [+27.7, -28.5],
            [+27.7, -33.5],
            [+26.2, -33.5],
            [+26.2, -39.0],
            [+34.0, -39.0],
            [+34.0, +39.0],
            [-34.0, +39.0],
        ],
        dtype=np.float64,
    )
    ankle_mesh = TriangleMesh.extrude(
        ankle_outer,
        0.0,
        56.0,
        holes=[circle_2d(0.0, +12.0, 18.55, 30)],  # Horizontal ankle_roll F6805-2RS (25x37x7mm)
    )
    _emit(
        "ankle_roll_clevis",
        ankle_mesh,
        qty=2,
        plate=8,
        material="PA12-CF15",
        walls=6,
        infill=40,
        orient="Side-lying XY (aligned ±24mm sole-bolt channels matching foot_rigid_sole M4s)",
        anneal="80 C / 4 h",
        cots=["1x F6805-2RS (25x37x7mm) ankle roll bearing per foot", "4x M4x22 + DIN 9021 washers + captive nuts"],
        notes="Vertical ankle roll clevis with aligned ±24mm M4 flange channels bolting flat to foot_rigid_sole.",
    )

    _emit(
        "foot_tpu_pad",
        TriangleMesh.cylinder(14.0, 16.0, segments=28),
        qty=8,
        plate=9,
        material="TPU-95A",
        walls=3,
        infill=25,
        orient="Flat XY",
        anneal="None",
        cots=["8x M4 washer + cyanoacrylate into loadcell center"],
        notes="Shock-absorbing ground contact pad (28mm dia x 16mm).",
    )

    # 5. Torso Mirrored Left & Right Open C-Skin Clam-Shells (160x130x160mm -> zero middle dividing wall!) + Inner Trays
    skin_outer = rounded_rect_2d(torso_x, 0.5 * torso_y, r=10.0)  # 160 x 130 mm
    # Open L/C wall profile leaving inner centerline completely unobstructed for 48V battery & Mini-PC sled!
    c_wall = np.array(
        [
            [-80.0, -65.0],
            [+80.0, -65.0],
            [+80.0, +65.0],
            [+74.0, +65.0],
            [+74.0, -59.0],
            [-74.0, -59.0],
            [-74.0, +65.0],
            [-80.0, +65.0],
        ],
        dtype=np.float64,
    )
    torso_l_shell = TriangleMesh.extrude(c_wall, 0.0, 0.5 * torso_z)  # 160 x 130 x 160 mm, 1-component open C-skin!
    _emit(
        "torso_shell_left",
        torso_l_shell,
        qty=2,
        plate=10,
        material="PETG-CF",
        walls=5,
        infill=25,
        orient="Upright XY (open-back C-skin, 6mm wall, zero internal wall)",
        anneal="None",
        cots=["4x 300mm 2020 Al cage rails", "24x M4x12 + T-nuts"],
        notes="Left/Front-Left open 160x130x160mm C-skin shell keeping entire interior open for battery & Mini-PC.",
    )
    _emit(
        "torso_shell_right",
        torso_l_shell.mirror_y(),
        qty=2,
        plate=11,
        material="PETG-CF",
        walls=5,
        infill=25,
        orient="Upright XY (mirrored right shell)",
        anneal="None",
        cots=["Symmetric mirrored counterpart of torso_shell_left"],
        notes="Mirrored Right/Front-Right open 160x130x160mm C-skin shell.",
    )

    # Interior Avionics & Battery Trays (144 x 206 mm fits cleanly inside 160x260mm 2020 cage & flat on 210mm bed!)
    bat_tray = TriangleMesh.extrude(
        rounded_rect_2d(144.0, 206.0, r=8.0),
        0.0,
        8.0,
        holes=[
            circle_2d(-56.0, -92.0, 2.25, 14),  # 2020 cage M4 corner L-bracket mounts (inside 160mm X!)
            circle_2d(+56.0, -92.0, 2.25, 14),
            circle_2d(-56.0, +92.0, 2.25, 14),
            circle_2d(+56.0, +92.0, 2.25, 14),
            circle_2d(0.0, -45.0, 11.0, 20),  # XT90-S anti-spark cutout
            circle_2d(0.0, +25.0, 28.0, 24),  # Weight relief + airflow
        ],
    )
    _emit(
        "torso_battery_tray_rear",
        bat_tray,
        qty=1,
        plate=12,
        material="PA12-CF15",
        walls=5,
        infill=35,
        orient="Flat XY (144x206mm fits cleanly inside 160mm torso & 210mm bed)",
        anneal="80 C / 4 h",
        cots=["1x 48V 12Ah pack (210x145x70mm vertical-edge)", "XT90-S anti-spark"],
        notes="Supports 2.65kg battery vertically above waist_pitch; bolt holes sit inside 160mm torso X depth.",
    )

    minipc_tray = TriangleMesh.extrude(
        rounded_rect_2d(144.0, 206.0, r=8.0),
        0.0,
        8.0,
        holes=[
            circle_2d(-47.5, -47.5, 2.00, 14),  # 115x115mm NUC/Jetson M3 silicone vibration isolators
            circle_2d(+47.5, -47.5, 2.00, 14),
            circle_2d(-47.5, +47.5, 2.00, 14),
            circle_2d(+47.5, +47.5, 2.00, 14),
            circle_2d(-56.0, -92.0, 2.25, 14),  # 2020 L-bracket mounts (inside 160mm X!)
            circle_2d(+56.0, -92.0, 2.25, 14),
            circle_2d(-56.0, +92.0, 2.25, 14),
            circle_2d(+56.0, +92.0, 2.25, 14),
            circle_2d(0.0, 0.0, 24.0, 24),  # Center chimney vent
        ],
    )
    _emit(
        "torso_minipc_dcdc_carrier",
        minipc_tray,
        qty=1,
        plate=13,
        material="PETG-CF",
        walls=5,
        infill=30,
        orient="Flat XY (144x206mm)",
        anneal="None",
        cots=[
            "1x Mini-PC NUC/Jetson Orin (115x115x45mm) + 4x M3 silicone dampers",
            "1x Isolated 48V->19V 95W + 1x 48V->12V 150W DC-DC + 48V 100A Contactor",
            "2x Dual-Channel USB-CAN-FD ISO1042 adapters (can0..can3)",
        ],
        notes="Avionics tray sized 144x206mm to clear torso X=160mm cage rails & wire 4 isolated CAN-FD buses.",
    )

    _emit(
        "torso_cooling_fan_shroud",
        TriangleMesh.extrude(rounded_rect_2d(145.0, 78.0, r=8.0), 0.0, 12.0, holes=[circle_2d(-34.0, 0.0, 27.0, 30), circle_2d(+34.0, 0.0, 27.0, 30)]),
        qty=1,
        plate=14,
        material="PETG",
        walls=4,
        infill=25,
        orient="Flat XY",
        anneal="None",
        cots=["2x 60x60x15mm 12V PWM exhaust fans"],
        notes="Rear-upper chimney exhaust blowing warm DC-DC/Mini-PC air away from head RGB-D lens.",
    )

    # 6. Upper Arm Bearing Clevis + Coaxial Bolted CF Clamp, Corrected OB-QR-54 Mount, Module #0 & 1-Comp Head
    ua_clevis_holes = [
        circle_2d(+34.0, 0.0, 18.55, 28),  # F6805 shoulder / F6803 elbow bore
        circle_2d(-6.0, 0.0, 7.0, 18),  # internal wire window
        circle_2d(-46.0, -19.0, 2.15, 14),  # Exact 18x38mm M4 pattern matching upper_arm_cf_clamp_block!
        circle_2d(-46.0, +19.0, 2.15, 14),
        circle_2d(-28.0, -19.0, 2.15, 14),
        circle_2d(-28.0, +19.0, 2.15, 14),
    ]
    _emit(
        "upper_arm_bearing_clevis",
        TriangleMesh.extrude(rounded_rect_2d(132.0, 62.0, r=10.0), 0.0, 26.0, holes=ua_clevis_holes),
        qty=4,
        plate=15,
        material="PA12-CF15",
        walls=5,
        infill=35,
        orient="Side-lying XY",
        anneal="80 C / 4 h",
        cots=["F6805 / F6803 bearings"],
        notes="Arm bearing clevis sharing exact 18x38mm M4 pattern coaxially with upper_arm_cf_clamp_block.",
    )

    uac_mesh = _bolted_cf_clamp_half(38.0, 56.0, 18.0, 11.10, [0.0], [-9.0, +9.0], [-19.0, +19.0])
    _emit(
        "upper_arm_cf_clamp_block",
        uac_mesh,
        qty=8,
        plate=16,
        material="PA12-CF15",
        walls=5,
        infill=40,
        orient="Flat XY clamshell half (clamps Ø22.2mm CF tube via coaxial Z M4 bolts)",
        anneal="80 C / 4 h",
        cots=["1x Ø22x19x180mm 3K CF tube per arm", "4x M4x70 Gr12.9 bolts + Nyloc"],
        notes="Bolted hollow Ø22.2mm arm CF clamshell carrying internal CAN-FD + 12V SELV tool harness.",
    )

    _emit(
        "forearm_wrist_qr_mount",
        _dovetail_receiver_block(),
        qty=2,
        plate=17,
        material="PA12-CF15",
        walls=6,
        infill=45,
        orient="Flat XY (8mm solid rear backstop + radial +X M8 plunger slot + >=0.35mm mouth clearance)",
        anneal="80 C / 4 h",
        cots=["1x M8x1.0 spring indexing plunger", "1x XT30PB(2+2) SELV + CAN-FD plug"],
        notes=f"OB-QR-54 female mount with 8mm backstop & radial cheek M8 slot: mouth {2*(0.5*OBQR54_MALE_TIP_W_MM - OBQR54_DOVETAIL_DEPTH_MM/math.tan(math.radians(60)) + OBQR54_FDM_CLEARANCE_SIDE_MM) + 1.5:.1f}mm < floor {OBQR54_MALE_TIP_W_MM + 2*OBQR54_FDM_CLEARANCE_SIDE_MM + 1.5:.1f}mm.",
    )

    # Module #0: Side-printed single-shell male OB-QR-54 gripper carrier (CAN Tag ID 0x21)
    grip_prof = obqr54_male_flange_profile_2d(flange_w=64.0, flange_t=10.0, front_stem_w=46.0, front_stem_l=24.0)
    grip_holes = [
        circle_2d(-22.0, +5.0, 2.15, 12),
        circle_2d(+22.0, +5.0, 2.15, 12),
        circle_2d(0.0, +22.0, 6.2, 18),  # GRIPPER_LINEAR actuator shaft bore
    ]
    _emit(
        "gripper_module_obqr54",
        TriangleMesh.extrude(grip_prof, 0.0, 34.0, holes=grip_holes),
        qty=2,
        plate=18,
        material="PA12-CF15",
        walls=5,
        infill=40,
        orient="Side-printed upright along insertion axis Z=34mm (100% supportless, 1-component)",
        anneal="80 C / 4 h",
        cots=["GRIPPER_LINEAR (OB-LIN-2204) jaw carrier + STM32G0B1 Tool-Tag PCB (CAN ID 0x21)"],
        notes="Module #0: 1-component supportless OB-QR-54 male dovetail gripper carrier (CAN ID 0x21).",
    )

    # 1-Component Hollow Upper RGB-D Head Shell with Solid 10mm Floor (extrude_regions -> connected_components == 1)
    head_mesh = TriangleMesh.extrude_regions(
        circle_2d(0.0, 0.0, 74.0, 40),
        sub_regions=[(circle_2d(0.0, 0.0, 66.0, 40), 10.0)],
        default_z=82.0,
        z0=0.0,
    )
    _emit(
        "head_rgbd_shell",
        head_mesh,
        qty=1,
        plate=19,
        material="PETG",
        walls=4,
        infill=20,
        orient="Base flat XY (single-piece stepped dome)",
        anneal="None",
        cots=["1x USB3 RGB-D sensor + F6803 neck bearings (4x M3 bottom mount inserts)"],
        notes="Single-component stepped head sensor shell (zero floating rings).",
    )

    specs = [PrintPartSpec(**item) for item in specs_raw]
    primary_specs = [s for s in specs if "fallback" not in s.part_id]
    total_parts = sum(s.quantity_per_robot for s in primary_specs)
    total_vol_cm3 = round(sum(s.quantity_per_robot * s.audit["volume_cm3"] for s in primary_specs), 1)
    est_plastic_kg = round(total_vol_cm3 * 0.48 * 1.18 / 1000.0, 2)

    plan = {
        "spec_version": spec["robot"]["version"],
        "home_printer_bed_mm": [220, 220, 220],
        "safe_print_envelope_mm": [210, 210, 205],
        "unique_stl_files": len(specs),
        "total_printed_parts_per_robot": total_parts,
        "total_stl_geometry_cm3": total_vol_cm3,
        "estimated_printed_filament_kg": est_plastic_kg,
        "estimated_spools_1kg": math.ceil(est_plastic_kg * 1.15),
        "all_watertight": all(s.audit["watertight"] for s in specs),
        "all_watertight_1comp": all(s.audit["watertight"] and s.audit["connected_components"] == 1 for s in specs),
        "all_fit_210mm_home_bed": all(s.audit["fits_safe_envelope_210mm"] for s in specs),
        "parts": [asdict(s) for s in specs],
    }
    expected_stls = {f"{s.part_id}.stl" for s in specs}
    for old_stl in cad_dir.glob("*.stl"):
        if old_stl.name not in expected_stls:
            old_stl.unlink()

    plan_path = plan_dir / "build_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    _ = skin_outer
    return specs, plan_path


if __name__ == "__main__":
    parts, ppath = generate_humanoid_stl_parts()
    print(f"Generated {len(parts)} 1-component watertight STL parts -> {ppath}")
