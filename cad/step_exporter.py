"""Parametric editable CAD exporter: ISO 10303-21 STEP AP214 assembly + OpenSCAD (.scad) source."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, load_spec


class _StepBuilder:
    """Minimal valid ISO 10303-21 AP214 faceted B-Rep STEP file builder for box/prism assemblies."""

    def __init__(self, project_name: str = "OpenBiped_v0.3.0") -> None:
        self.project_name = project_name
        self.lines: list[str] = []
        self._id = 1

    def add(self, entity_str: str) -> int:
        eid = self._id
        self._id += 1
        self.lines.append(f"#{eid}={entity_str};")
        return eid

    def add_box(self, name: str, cx: float, cy: float, cz: float, sx: float, sy: float, sz: float) -> int:
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        pts = [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
        cp = [self.add(f"CARTESIAN_POINT('',({x:.3f},{y:.3f},{z:.3f}))") for x, y, z in pts]
        vp = [self.add(f"VERTEX_POINT('',#{p})") for p in cp]

        quads = [
            ("BOT", [0, 3, 2, 1], (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
            ("TOP", [4, 5, 6, 7], (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
            ("FRONT", [0, 1, 5, 4], (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),
            ("BACK", [2, 3, 7, 6], (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
            ("LEFT", [3, 0, 4, 7], (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ("RIGHT", [1, 2, 6, 5], (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ]
        face_ids: list[int] = []
        for tag, idx4, nrm, refd in quads:
            oe_ids: list[int] = []
            for k in range(4):
                u, v = vp[idx4[k]], vp[idx4[(k + 1) % 4]]
                du = pts[idx4[(k + 1) % 4]][0] - pts[idx4[k]][0]
                dv = pts[idx4[(k + 1) % 4]][1] - pts[idx4[k]][1]
                dw = pts[idx4[(k + 1) % 4]][2] - pts[idx4[k]][2]
                ln = (du * du + dv * dv + dw * dw) ** 0.5 or 1.0
                dir_id = self.add(f"DIRECTION('',({du / ln:.6f},{dv / ln:.6f},{dw / ln:.6f}))")
                vec_id = self.add(f"VECTOR('',#{dir_id},{ln:.3f})")
                line_id = self.add(f"LINE('',#{cp[idx4[k]]},#{vec_id})")
                ec_id = self.add(f"EDGE_CURVE('',#{u},#{v},#{line_id},.T.)")
                oe_ids.append(self.add(f"ORIENTED_EDGE('',*,*,#{ec_id},.T.)"))
            loop_id = self.add("EDGE_LOOP('',(" + ",".join(f"#{o}" for o in oe_ids) + "))")
            fb_id = self.add(f"FACE_OUTER_BOUND('',#{loop_id},.T.)")
            ndir = self.add(f"DIRECTION('',({nrm[0]:.3f},{nrm[1]:.3f},{nrm[2]:.3f}))")
            rdir = self.add(f"DIRECTION('',({refd[0]:.3f},{refd[1]:.3f},{refd[2]:.3f}))")
            ax_id = self.add(f"AXIS2_PLACEMENT_3D('',#{cp[idx4[0]]},#{ndir},#{rdir})")
            pln_id = self.add(f"PLANE('',#{ax_id})")
            face_ids.append(self.add(f"ADVANCED_FACE('{name}_{tag}',(#{fb_id}),#{pln_id},.T.)"))

        shell_id = self.add("CLOSED_SHELL('',(" + ",".join(f"#{f}" for f in face_ids) + "))")
        return self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell_id})")

    def render(self, solid_ids: list[int]) -> str:
        o_pt = self.add("CARTESIAN_POINT('',(0.0,0.0,0.0))")
        z_d = self.add("DIRECTION('',(0.0,0.0,1.0))")
        x_d = self.add("DIRECTION('',(1.0,0.0,0.0))")
        world_ax = self.add(f"AXIS2_PLACEMENT_3D('',#{o_pt},#{z_d},#{x_d})")
        unit_len = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        unit_ang = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        unit_sol = self.add("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))")
        unc = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.01),#{unit_len},'distance_accuracy_value','CONFUSION')")
        ctx = self.add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit_len},#{unit_ang},#{unit_sol}))REPRESENTATION_CONTEXT('Context3D','3D'))")
        items = ",".join(f"#{s}" for s in [world_ax] + solid_ids)
        rep = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{self.project_name}',({items}),#{ctx})")
        app_ctx = self.add("APPLICATION_CONTEXT('automotive_design')")
        self.add(f"APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#{app_ctx})")
        prod = self.add(f"PRODUCT('{self.project_name}','{self.project_name}','Open-Source Editable Humanoid CAD',(#{app_ctx}))")
        pdf = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pdc = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

        header = (
            "ISO-10303-21;\n"
            "HEADER;\n"
            f"FILE_DESCRIPTION(('OpenBiped Parametric B-Rep CAD ({self.project_name})'),'2;1');\n"
            f"FILE_NAME('{self.project_name}.step','2026-12-17T00:00:00',('OpenBiped Contributors'),('MIT'),'OpenBiped STEP Exporter','','');\n"
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
            "ENDSEC;\nDATA;\n"
        )
        return header + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n"


def export_editable_cad(
    spec_path: Path = DEFAULT_SPEC_PATH,
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate editable ISO 10303-21 STEP (.step) + OpenSCAD (.scad) CAD directly from robot_spec.yaml."""
    spec: dict[str, Any] = load_spec(spec_path)
    dims = spec["dimensions"]
    cad_dir = out_dir or (REPO_ROOT / "cad")
    cad_dir.mkdir(parents=True, exist_ok=True)

    hip_y = dims["hip_offset_y_m"] * 1000.0
    pel_x, pel_y, pel_z = [v * 1000.0 for v in dims["pelvis_size_xyz_m"]]
    tor_x, tor_y, tor_z = [v * 1000.0 for v in dims["torso_size_xyz_m"]]
    thigh_l = dims["thigh_length_m"] * 1000.0
    shin_l = dims["shin_length_m"] * 1000.0
    foot_l = dims["foot_length_m"] * 1000.0
    foot_w = dims["foot_width_m"] * 1000.0
    foot_h = dims["foot_thickness_m"] * 1000.0
    sh_y = dims["shoulder_offset_y_m"] * 1000.0
    ua_l = dims["upper_arm_length_m"] * 1000.0
    fa_l = dims["forearm_length_m"] * 1000.0

    # 1. Editable OpenSCAD assembly & parametric single-source module definitions
    scad = f"""// OpenBiped Parametric Editable CAD (auto-generated from config/robot_spec.yaml)
// Open cleanly in OpenSCAD / FreeCAD to tweak dimensions or export modified components!
$fn = 48;

hip_offset_y = {hip_y:.2f};
pelvis_xyz = [{pel_x:.2f}, {pel_y:.2f}, {pel_z:.2f}];
torso_xyz  = [{tor_x:.2f}, {tor_y:.2f}, {tor_z:.2f}];
thigh_len  = {thigh_l:.2f};
shin_len   = {shin_l:.2f};
foot_xyz   = [{foot_l:.2f}, 106.0, {foot_h:.2f}];
shoulder_y = {sh_y:.2f};
upper_arm  = {ua_l:.2f};
forearm    = {fa_l:.2f};
obqr54_tip_w = 33.0;
obqr54_depth = 10.5;

module pelvis_half_assembly() {{
    difference() {{
        translate([-pelvis_xyz[0]/2, -pelvis_xyz[1]/2, 0]) cube(pelvis_xyz);
        translate([0, 0, -1]) cylinder(h=pelvis_xyz[2]+2, r=26.05); // Central waist_yaw F6808
        for (sy = [-1, 1]) translate([0, sy*hip_offset_y, -1]) cylinder(h=pelvis_xyz[2]+2, r=26.05); // hip_yaw
    }}
}}

module torso_assembly() {{
    translate([-torso_xyz[0]/2, -torso_xyz[1]/2, pelvis_xyz[2] + 40])
        difference() {{
            cube(torso_xyz);
            translate([8, 8, 8]) cube([torso_xyz[0]-16, torso_xyz[1]-16, torso_xyz[2]-16]); // Mini-PC + 48V bay
        }}
}}

module leg_limb(side_y) {{
    translate([0, side_y, -thigh_len/2]) cube([64, 64, thigh_len], center=true);
    translate([0, side_y, -thigh_len - shin_len/2]) cube([54, 54, shin_len], center=true);
    translate([25, side_y, -thigh_len - shin_len - foot_xyz[2]/2]) cube(foot_xyz, center=true);
}}

module arm_limb(side_y) {{
    z0 = pelvis_xyz[2] + torso_xyz[2];
    translate([0, side_y, z0 - upper_arm/2]) cylinder(h=upper_arm, r=28, center=true);
    translate([0, side_y, z0 - upper_arm - forearm/2]) cylinder(h=forearm, r=25, center=true);
}}

pelvis_half_assembly();
torso_assembly();
for (sy = [-hip_offset_y, hip_offset_y]) leg_limb(sy);
for (sy = [-shoulder_y, shoulder_y]) arm_limb(sy);
"""
    scad_path = cad_dir / "openbiped_parametric.scad"
    scad_path.write_text(scad, encoding="utf-8")

    # 2. ISO 10303-21 STEP AP214 solid B-Rep assembly (editable in Fusion 360 / FreeCAD / Onshape!)
    sb = _StepBuilder("OpenBiped_v0.3.0")
    solids = [
        sb.add_box("pelvis_link", 0.0, 0.0, 743.8, pel_x, pel_y, pel_z),
        sb.add_box("torso_chassis", 0.0, 0.0, 743.8 + 0.5 * pel_z + 0.5 * tor_z + 40.0, tor_x, tor_y, tor_z),
        sb.add_box("head_rgbd", 0.0, 0.0, 743.8 + pel_z + tor_z + 95.0, 148.0, 148.0, 82.0),
        sb.add_box("left_thigh", 0.0, +hip_y, 743.8 - 0.5 * thigh_l, 76.0, 96.0, thigh_l),
        sb.add_box("right_thigh", 0.0, -hip_y, 743.8 - 0.5 * thigh_l, 76.0, 96.0, thigh_l),
        sb.add_box("left_shin", 0.0, +hip_y, 743.8 - thigh_l - 0.5 * shin_l, 64.0, 82.0, shin_l),
        sb.add_box("right_shin", 0.0, -hip_y, 743.8 - thigh_l - 0.5 * shin_l, 64.0, 82.0, shin_l),
        sb.add_box("left_foot", 25.0, +hip_y, 0.5 * foot_h, foot_l, foot_w + 11.0, foot_h),
        sb.add_box("right_foot", 25.0, -hip_y, 0.5 * foot_h, foot_l, foot_w + 11.0, foot_h),
        sb.add_box("left_upper_arm", 0.0, +sh_y, 743.8 + pel_z + tor_z - 0.5 * ua_l, 56.0, 56.0, ua_l),
        sb.add_box("right_upper_arm", 0.0, -sh_y, 743.8 + pel_z + tor_z - 0.5 * ua_l, 56.0, 56.0, ua_l),
        sb.add_box("left_forearm_obqr54", 0.0, +sh_y, 743.8 + pel_z + tor_z - ua_l - 0.5 * fa_l, 50.0, 50.0, fa_l),
        sb.add_box("right_forearm_obqr54", 0.0, -sh_y, 743.8 + pel_z + tor_z - ua_l - 0.5 * fa_l, 50.0, 50.0, fa_l),
    ]
    step_path = cad_dir / "openbiped_assembly.step"
    step_path.write_text(sb.render(solids), encoding="utf-8")
    return step_path, scad_path
