"""Parametric MJCF and URDF generator driven by config/robot_spec.yaml (Series 1 & Series 2)."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC_PATH = REPO_ROOT / "config" / "robot_spec.yaml"


def load_spec(spec_path: Path = DEFAULT_SPEC_PATH) -> dict[str, Any]:
    """Load the single-source-of-truth YAML robot specification."""
    with spec_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def box_inertia(mass: float, sx: float, sy: float, sz: float) -> tuple[float, float, float]:
    """Diagonal inertia tensor (Ixx, Iyy, Izz) of a solid box."""
    ixx = (1.0 / 12.0) * mass * (sy * sy + sz * sz)
    iyy = (1.0 / 12.0) * mass * (sx * sx + sz * sz)
    izz = (1.0 / 12.0) * mass * (sx * sx + sy * sy)
    return ixx, iyy, izz


def cylinder_inertia_z(mass: float, radius: float, length: float) -> tuple[float, float, float]:
    """Diagonal inertia tensor (Ixx, Iyy, Izz) of a solid cylinder aligned along Z."""
    ixx = (1.0 / 12.0) * mass * (3.0 * radius * radius + length * length)
    iyy = ixx
    izz = 0.5 * mass * radius * radius
    return ixx, iyy, izz


def sphere_inertia(mass: float, radius: float) -> tuple[float, float, float]:
    """Diagonal inertia tensor (Ixx, Iyy, Izz) of a solid sphere."""
    val = 0.4 * mass * radius * radius
    return val, val, val


def _fmt(vals: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{v:.6g}" for v in vals)


def compute_standing_pelvis_z(spec: dict[str, Any]) -> float:
    """Compute pelvis center height at default_q so foot soles rest on z=0."""
    dims = spec["dimensions"]
    jmap = {j["name"]: j["default_q"] for j in spec["joints"]}
    th_p = jmap["left_hip_pitch"]
    kn_p = jmap["left_knee_pitch"]
    pelvis_to_hip_z = -dims["hip_offset_z_m"]
    thigh_z = dims["thigh_length_m"] * math.cos(th_p)
    shin_z = dims["shin_length_m"] * math.cos(th_p + kn_p)
    ankle_z = dims["ankle_height_m"]
    return pelvis_to_hip_z + thigh_z + shin_z + ankle_z


def _joint_index(spec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    families = spec["actuator_families"]
    out: dict[str, dict[str, Any]] = {}
    for j in spec["joints"]:
        fam = families[j["family"]]
        out[j["name"]] = {**j, **fam}
    return out


def _indent(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for child in elem:
            _indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = i
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def generate_mjcf(spec: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Generate openbiped.xml and scene.xml in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dims = spec["dimensions"]
    masses = spec["masses_kg"]
    sim_cfg = spec["simulation"]
    jmap = _joint_index(spec)
    stand_z = compute_standing_pelvis_z(spec)

    mj = ET.Element("mujoco", model=spec["robot"]["name"])
    ET.SubElement(mj, "compiler", angle="radian", coordinate="local", inertiafromgeom="false")
    ET.SubElement(
        mj,
        "option",
        timestep=str(sim_cfg["physics_dt_s"]),
        gravity=_fmt(spec["robot"]["gravity"]),
        integrator="implicitfast",
        iterations="50",
        solver="Newton",
    )

    default = ET.SubElement(mj, "default")
    ET.SubElement(default, "joint", limited="true")
    ET.SubElement(
        default,
        "geom",
        condim="4",
        friction=_fmt(sim_cfg["floor_friction"]),
        solref=_fmt(sim_cfg["contact_solref"]),
        solimp=_fmt(sim_cfg["contact_solimp"]),
    )

    worldbody = ET.SubElement(mj, "worldbody")
    pelvis = ET.SubElement(worldbody, "body", name="pelvis", pos=f"0 0 {stand_z:.6f}")
    ET.SubElement(pelvis, "freejoint", name="floating_base")
    px, py, pz = dims["pelvis_size_xyz_m"]
    p_ixx, p_iyy, p_izz = box_inertia(masses["pelvis"], px, py, pz)
    ET.SubElement(
        pelvis,
        "inertial",
        pos="0 0 0",
        mass=f"{masses['pelvis']:.6f}",
        diaginertia=f"{p_ixx:.6e} {p_iyy:.6e} {p_izz:.6e}",
    )
    ET.SubElement(
        pelvis,
        "geom",
        name="pelvis_geom",
        type="box",
        size=f"{px/2:.6f} {py/2:.6f} {pz/2:.6f}",
        rgba="0.22 0.26 0.32 1",
        contype="5",
        conaffinity="13",
    )
    ET.SubElement(pelvis, "site", name="imu_site", pos="0 0 0", size="0.015")

    def add_joint(parent: ET.Element, jname: str) -> None:
        jd = jmap[jname]
        ET.SubElement(
            parent,
            "joint",
            name=jname,
            type=jd.get("type", "hinge"),
            axis=_fmt(jd["axis"]),
            range=_fmt(jd["range_rad"]),
            armature=f"{jd['armature']:.6f}",
            damping=f"{jd['damping']:.6f}",
        )

    def add_inertial(parent: ET.Element, pos: tuple[float, float, float], mass: float, diag: tuple[float, float, float]) -> None:
        ET.SubElement(
            parent,
            "inertial",
            pos=_fmt(pos),
            mass=f"{mass:.6f}",
            diaginertia=f"{diag[0]:.6e} {diag[1]:.6e} {diag[2]:.6e}",
        )

    contact_excludes: list[tuple[str, str]] = []
    foot_sensor_sites: list[str] = []
    gripper_sensor_sites: list[str] = []

    # Legs (12 DoF)
    for side, sign in (("left", 1.0), ("right", -1.0)):
        hip_y = sign * dims["hip_offset_y_m"]
        hip_z = dims["hip_offset_z_m"]
        b_hy = ET.SubElement(pelvis, "body", name=f"{side}_hip_yaw_link", pos=f"0 {hip_y:.6f} {hip_z:.6f}")
        add_joint(b_hy, f"{side}_hip_yaw")
        add_inertial(b_hy, (0, 0, 0), masses["hip_yaw_link"], sphere_inertia(masses["hip_yaw_link"], 0.04))
        ET.SubElement(b_hy, "geom", name=f"{side}_hip_yaw_geom", type="sphere", size="0.036", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        b_hr = ET.SubElement(b_hy, "body", name=f"{side}_hip_roll_link", pos="0 0 0")
        add_joint(b_hr, f"{side}_hip_roll")
        add_inertial(b_hr, (0, 0, 0), masses["hip_roll_link"], sphere_inertia(masses["hip_roll_link"], 0.04))
        ET.SubElement(b_hr, "geom", name=f"{side}_hip_roll_geom", type="sphere", size="0.038", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        th_l, th_r = dims["thigh_length_m"], dims["thigh_radius_m"]
        b_th = ET.SubElement(b_hr, "body", name=f"{side}_thigh_link", pos="0 0 0")
        add_joint(b_th, f"{side}_hip_pitch")
        add_inertial(b_th, (0, 0, -th_l * 0.45), masses["thigh"], cylinder_inertia_z(masses["thigh"], th_r, th_l))
        ET.SubElement(
            b_th,
            "geom",
            name=f"{side}_thigh_geom",
            type="capsule",
            fromto=f"0 0 -0.02 0 0 {-th_l + 0.02:.6f}",
            size=f"{th_r:.6f}",
            rgba="0.18 0.42 0.68 1",
            contype="5",
            conaffinity="13",
        )

        sh_l, sh_r = dims["shin_length_m"], dims["shin_radius_m"]
        b_sh = ET.SubElement(b_th, "body", name=f"{side}_shin_link", pos=f"0 0 {-th_l:.6f}")
        add_joint(b_sh, f"{side}_knee_pitch")
        add_inertial(b_sh, (0, 0, -sh_l * 0.45), masses["shin"], cylinder_inertia_z(masses["shin"], sh_r, sh_l))
        ET.SubElement(
            b_sh,
            "geom",
            name=f"{side}_shin_geom",
            type="capsule",
            fromto=f"0 0 -0.02 0 0 {-sh_l + 0.02:.6f}",
            size=f"{sh_r:.6f}",
            rgba="0.25 0.55 0.80 1",
            contype="5",
            conaffinity="13",
        )

        b_ap = ET.SubElement(b_sh, "body", name=f"{side}_ankle_pitch_link", pos=f"0 0 {-sh_l:.6f}")
        add_joint(b_ap, f"{side}_ankle_pitch")
        add_inertial(b_ap, (0, 0, 0), masses["ankle_pitch_link"], sphere_inertia(masses["ankle_pitch_link"], 0.025))
        ET.SubElement(b_ap, "geom", name=f"{side}_ankle_geom", type="sphere", size="0.024", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        fl, fw, ft, ff, ah = dims["foot_length_m"], dims["foot_width_m"], dims["foot_thickness_m"], dims["foot_forward_offset_m"], dims["ankle_height_m"]
        b_ft = ET.SubElement(b_ap, "body", name=f"{side}_foot_link", pos="0 0 0")
        add_joint(b_ft, f"{side}_ankle_roll")
        add_inertial(b_ft, (ff, 0, -ah * 0.6), masses["foot"], box_inertia(masses["foot"], fl, fw, ft))
        ET.SubElement(
            b_ft,
            "geom",
            name=f"{side}_foot_body_geom",
            type="box",
            pos=f"{ff:.6f} 0 {-ah * 0.45:.6f}",
            size=f"{fl/2:.6f} {fw/2:.6f} {(ft - 0.012)/2:.6f}",
            rgba="0.16 0.20 0.25 1",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(b_ft, "site", name=f"{side}_foot_site", pos=f"{ff:.6f} 0 {-ah:.6f}", size="0.012")

        pad_r = 0.012
        pad_z = -ah + pad_r
        cx_front = ff + fl * 0.42
        cx_back = ff - fl * 0.42
        cy_out = fw * 0.42
        for tag, px_c, py_c in (
            ("fl", cx_front, cy_out),
            ("fr", cx_front, -cy_out),
            ("bl", cx_back, cy_out),
            ("br", cx_back, -cy_out),
        ):
            ET.SubElement(
                b_ft,
                "geom",
                name=f"{side}_foot_pad_{tag}",
                type="sphere",
                pos=f"{px_c:.6f} {py_c:.6f} {pad_z:.6f}",
                size=f"{pad_r:.6f}",
                rgba="0.85 0.35 0.15 1",
                contype="2",
                conaffinity="1",
            )
            sname = f"{side}_foot_sensor_{tag}"
            ET.SubElement(b_ft, "site", name=sname, pos=f"{px_c:.6f} {py_c:.6f} {-ah:.6f}", size="0.014")
            foot_sensor_sites.append(sname)

        contact_excludes.append(("pelvis", f"{side}_thigh_link"))
        contact_excludes.append((f"{side}_thigh_link", f"{side}_shin_link"))
        contact_excludes.append((f"{side}_shin_link", f"{side}_foot_link"))

    # Torso (Waist Yaw + Waist Pitch)
    b_wy = ET.SubElement(pelvis, "body", name="waist_yaw_link", pos=f"0 0 {dims['waist_offset_z_m']:.6f}")
    add_joint(b_wy, "waist_yaw")
    add_inertial(b_wy, (0, 0, 0.02), masses["waist_yaw_link"], sphere_inertia(masses["waist_yaw_link"], 0.04))
    ET.SubElement(b_wy, "geom", name="waist_yaw_geom", type="cylinder", pos="0 0 0.02", size="0.045 0.02", rgba="0.40 0.45 0.52 1", contype="0", conaffinity="0")

    tx, ty, tz = dims["torso_size_xyz_m"]
    b_torso = ET.SubElement(b_wy, "body", name="torso_link", pos=f"0 0 {dims['waist_pitch_offset_z_m']:.6f}")
    add_joint(b_torso, "waist_pitch")
    add_inertial(b_torso, (0, 0, tz * 0.5), masses["torso"], box_inertia(masses["torso"], tx, ty, tz))
    ET.SubElement(
        b_torso,
        "geom",
        name="torso_geom",
        type="box",
        pos=f"0 0 {tz * 0.5:.6f}",
        size=f"{tx/2:.6f} {ty/2:.6f} {tz/2:.6f}",
        rgba="0.26 0.30 0.37 1",
        contype="5",
        conaffinity="13",
    )
    contact_excludes.append(("pelvis", "torso_link"))

    # Arms (6 DoF) + Parallel Grippers (2 DoF) per side
    ua_l, ua_r = dims["upper_arm_length_m"], dims["upper_arm_radius_m"]
    fa_l, fa_r = dims["forearm_length_m"], dims["forearm_radius_m"]
    palm_l, fin_l = dims["palm_length_m"], dims["finger_length_m"]

    for side, sign in (("left", 1.0), ("right", -1.0)):
        sh_y = sign * dims["shoulder_offset_y_m"]
        sh_z = dims["shoulder_offset_z_m"]
        b_sp = ET.SubElement(b_torso, "body", name=f"{side}_shoulder_pitch_link", pos=f"0 {sh_y:.6f} {sh_z:.6f}")
        add_joint(b_sp, f"{side}_shoulder_pitch")
        add_inertial(b_sp, (0, 0, 0), masses["shoulder_pitch_link"], sphere_inertia(masses["shoulder_pitch_link"], 0.03))
        ET.SubElement(b_sp, "geom", name=f"{side}_sp_geom", type="sphere", size="0.028", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        b_sr = ET.SubElement(b_sp, "body", name=f"{side}_shoulder_roll_link", pos="0 0 0")
        add_joint(b_sr, f"{side}_shoulder_roll")
        add_inertial(b_sr, (0, 0, 0), masses["shoulder_roll_link"], sphere_inertia(masses["shoulder_roll_link"], 0.03))
        ET.SubElement(b_sr, "geom", name=f"{side}_sr_geom", type="sphere", size="0.028", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        b_ua = ET.SubElement(b_sr, "body", name=f"{side}_upper_arm_link", pos="0 0 0")
        add_joint(b_ua, f"{side}_shoulder_yaw")
        add_inertial(b_ua, (0, 0, -ua_l * 0.5), masses["upper_arm"], cylinder_inertia_z(masses["upper_arm"], ua_r, ua_l))
        ET.SubElement(
            b_ua,
            "geom",
            name=f"{side}_upper_arm_geom",
            type="capsule",
            fromto=f"0 0 -0.02 0 0 {-ua_l + 0.02:.6f}",
            size=f"{ua_r:.6f}",
            rgba="0.18 0.42 0.68 1",
            contype="5",
            conaffinity="13",
        )

        b_fa = ET.SubElement(b_ua, "body", name=f"{side}_forearm_link", pos=f"0 0 {-ua_l:.6f}")
        add_joint(b_fa, f"{side}_elbow_pitch")
        add_inertial(b_fa, (0, 0, -fa_l * 0.5), masses["forearm"], cylinder_inertia_z(masses["forearm"], fa_r, fa_l))
        ET.SubElement(
            b_fa,
            "geom",
            name=f"{side}_forearm_geom",
            type="capsule",
            fromto=f"0 0 -0.02 0 0 {-fa_l + 0.02:.6f}",
            size=f"{fa_r:.6f}",
            rgba="0.25 0.55 0.80 1",
            contype="5",
            conaffinity="13",
        )

        b_wry = ET.SubElement(b_fa, "body", name=f"{side}_wrist_yaw_link", pos=f"0 0 {-fa_l:.6f}")
        add_joint(b_wry, f"{side}_wrist_yaw")
        add_inertial(b_wry, (0, 0, 0), masses["wrist_yaw_link"], sphere_inertia(masses["wrist_yaw_link"], 0.02))
        ET.SubElement(b_wry, "geom", name=f"{side}_wry_geom", type="sphere", size="0.020", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

        b_palm = ET.SubElement(b_wry, "body", name=f"{side}_hand_palm_link", pos="0 0 0")
        add_joint(b_palm, f"{side}_wrist_pitch")
        add_inertial(b_palm, (0, 0, -0.02), masses["hand_palm"], box_inertia(masses["hand_palm"], 0.045, 0.09, 0.035))
        ET.SubElement(
            b_palm,
            "geom",
            name=f"{side}_palm_geom",
            type="box",
            pos="0 0 -0.018",
            size="0.022 0.046 0.016",
            rgba="0.20 0.24 0.30 1",
            contype="8",
            conaffinity="8",
        )
        ET.SubElement(b_palm, "site", name=f"{side}_hand_site", pos=f"0 0 {-palm_l:.6f}", size="0.012")
        ET.SubElement(
            b_palm,
            "camera",
            name=f"{side}_wrist_cam",
            pos="0.025 0 -0.020",
            fovy="65",
            xyaxes="0 -1 0 0 0 1",
        )

        # Parallel gripper fingers (contype=8, conaffinity=8 interacts with household objects!)
        for ftag, fsign in (("left", 1.0), ("right", -1.0)):
            b_fin = ET.SubElement(b_palm, "body", name=f"{side}_finger_{ftag}_link", pos=f"0 0 {-0.035 - fin_l * 0.5:.6f}")
            add_joint(b_fin, f"{side}_finger_{ftag}")
            add_inertial(b_fin, (0, 0, 0), masses["finger"], box_inertia(masses["finger"], 0.032, 0.012, fin_l))
            ET.SubElement(
                b_fin,
                "geom",
                name=f"{side}_finger_{ftag}_geom",
                type="box",
                pos=f"0 {fsign * 0.006:.6f} 0",
                size=f"0.016 0.006 {fin_l * 0.5:.6f}",
                rgba="0.90 0.42 0.14 1",
                friction="1.6 0.02 0.001",
                solref="0.005 1.0",
                contype="8",
                conaffinity="8",
            )
            fsite = f"{side}_finger_{ftag}_site"
            ET.SubElement(b_fin, "site", name=fsite, pos=f"0 {fsign * 0.006:.6f} 0", size="0.022")
            gripper_sensor_sites.append(fsite)
            contact_excludes.append((f"{side}_hand_palm_link", f"{side}_finger_{ftag}_link"))

        contact_excludes.append(("torso_link", f"{side}_upper_arm_link"))
        contact_excludes.append((f"{side}_upper_arm_link", f"{side}_forearm_link"))
        contact_excludes.append((f"{side}_forearm_link", f"{side}_hand_palm_link"))
        contact_excludes.append((f"{side}_finger_left_link", f"{side}_finger_right_link"))

    # Head + Camera Site
    hr = dims["head_radius_m"]
    b_ny = ET.SubElement(b_torso, "body", name="neck_yaw_link", pos=f"0 0 {dims['neck_offset_z_m']:.6f}")
    add_joint(b_ny, "neck_yaw")
    add_inertial(b_ny, (0, 0, 0.02), 0.1, sphere_inertia(0.1, 0.02))
    ET.SubElement(b_ny, "geom", name="neck_geom", type="cylinder", pos="0 0 0.02", size="0.022 0.02", rgba="0.45 0.50 0.58 1", contype="0", conaffinity="0")

    head_mass = masses["head"] - 0.1
    b_head = ET.SubElement(b_ny, "body", name="head_link", pos="0 0 0.04")
    add_joint(b_head, "neck_pitch")
    add_inertial(b_head, (0, 0, hr), head_mass, sphere_inertia(head_mass, hr))
    ET.SubElement(b_head, "geom", name="head_geom", type="sphere", pos=f"0 0 {hr:.6f}", size=f"{hr:.6f}", rgba="0.88 0.90 0.94 1", contype="5", conaffinity="13")
    ET.SubElement(b_head, "site", name="head_camera_site", pos=f"{hr:.6f} 0 {hr:.6f}", size="0.012")
    ET.SubElement(
        b_head,
        "camera",
        name="head_rgbd",
        pos=f"{hr:.6f} 0 {hr:.6f}",
        fovy="58",
        xyaxes="0 -1 0 0 0 1",
    )
    contact_excludes.append(("torso_link", "head_link"))

    contact = ET.SubElement(mj, "contact")
    for b1, b2 in contact_excludes:
        ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    actuator = ET.SubElement(mj, "actuator")
    for j in spec["joints"]:
        jd = jmap[j["name"]]
        p = jd["peak_torque_nm"]
        ET.SubElement(
            actuator,
            "motor",
            name=f"{j['name']}_act",
            joint=j["name"],
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-p:.6f} {p:.6f}",
        )

    sensor = ET.SubElement(mj, "sensor")
    ET.SubElement(sensor, "gyro", name="imu_gyro", site="imu_site")
    ET.SubElement(sensor, "accelerometer", name="imu_acc", site="imu_site")
    ET.SubElement(sensor, "framequat", name="pelvis_quat", objtype="site", objname="imu_site")
    ET.SubElement(sensor, "framepos", name="pelvis_pos", objtype="site", objname="imu_site")
    ET.SubElement(sensor, "framelinvel", name="pelvis_linvel", objtype="site", objname="imu_site")
    for j in spec["joints"]:
        ET.SubElement(sensor, "jointpos", name=f"{j['name']}_pos", joint=j["name"])
        ET.SubElement(sensor, "jointvel", name=f"{j['name']}_vel", joint=j["name"])
        ET.SubElement(sensor, "actuatorfrc", name=f"{j['name']}_frc", actuator=f"{j['name']}_act")
    for sname in foot_sensor_sites + gripper_sensor_sites:
        ET.SubElement(sensor, "touch", name=f"{sname}_touch", site=sname)

    keyframe = ET.SubElement(mj, "keyframe")
    default_qs = [j["default_q"] for j in spec["joints"]]
    qpos_stand = [0.0, 0.0, stand_z, 1.0, 0.0, 0.0, 0.0] + default_qs
    ET.SubElement(keyframe, "key", name="stand", qpos=" ".join(f"{v:.6f}" for v in qpos_stand))

    _indent(mj)
    robot_xml = out_dir / "openbiped.xml"
    ET.ElementTree(mj).write(robot_xml, encoding="utf-8", xml_declaration=True)

    scene = ET.Element("mujoco", model="openbiped_scene")
    ET.SubElement(scene, "include", file="openbiped.xml")
    ET.SubElement(scene, "visual")
    asset = ET.SubElement(scene, "asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1="0.88 0.90 0.93", rgb2="0.78 0.81 0.86", width="512", height="512")
    ET.SubElement(asset, "material", name="grid_mat", texture="grid", texrepeat="12 12", reflectance="0.1")
    swb = ET.SubElement(scene, "worldbody")
    ET.SubElement(swb, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    ET.SubElement(
        swb,
        "geom",
        name="floor",
        type="plane",
        size="25 25 0.05",
        material="grid_mat",
        contype="1",
        conaffinity="3",
        friction=_fmt(sim_cfg["floor_friction"]),
        solref=_fmt(sim_cfg["contact_solref"]),
        solimp=_fmt(sim_cfg["contact_solimp"]),
    )
    _indent(scene)
    scene_xml = out_dir / "scene.xml"
    ET.ElementTree(scene).write(scene_xml, encoding="utf-8", xml_declaration=True)

    return robot_xml, scene_xml


def generate_urdf(spec: dict[str, Any], out_path: Path) -> Path:
    """Generate synchronized URDF matching config/robot_spec.yaml."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dims = spec["dimensions"]
    masses = spec["masses_kg"]
    jmap = _joint_index(spec)

    robot = ET.Element("robot", name=spec["robot"]["name"])

    def add_link(name: str, xyz: tuple[float, float, float], mass: float, diag: tuple[float, float, float], geom_type: str, geom_attrs: dict[str, str]) -> None:
        lk = ET.SubElement(robot, "link", name=name)
        iner = ET.SubElement(lk, "inertial")
        ET.SubElement(iner, "origin", xyz=_fmt(xyz), rpy="0 0 0")
        ET.SubElement(iner, "mass", value=f"{mass:.6f}")
        ET.SubElement(iner, "inertia", ixx=f"{diag[0]:.6e}", ixy="0", ixz="0", iyy=f"{diag[1]:.6e}", iyz="0", izz=f"{diag[2]:.6e}")
        vis = ET.SubElement(lk, "visual")
        ET.SubElement(vis, "origin", xyz=_fmt(xyz), rpy="0 0 0")
        vg = ET.SubElement(vis, "geometry")
        ET.SubElement(vg, geom_type, **geom_attrs)
        col = ET.SubElement(lk, "collision")
        ET.SubElement(col, "origin", xyz=_fmt(xyz), rpy="0 0 0")
        cg = ET.SubElement(col, "geometry")
        ET.SubElement(cg, geom_type, **geom_attrs)

    def add_joint(jname: str, parent: str, child: str, xyz: tuple[float, float, float]) -> None:
        jd = jmap[jname]
        jtype = "prismatic" if jd.get("type") == "slide" else "revolute"
        jt = ET.SubElement(robot, "joint", name=jname, type=jtype)
        ET.SubElement(jt, "parent", link=parent)
        ET.SubElement(jt, "child", link=child)
        ET.SubElement(jt, "origin", xyz=_fmt(xyz), rpy="0 0 0")
        ET.SubElement(jt, "axis", xyz=_fmt(jd["axis"]))
        ET.SubElement(
            jt,
            "limit",
            lower=f"{jd['range_rad'][0]:.6f}",
            upper=f"{jd['range_rad'][1]:.6f}",
            effort=f"{jd['peak_torque_nm']:.6f}",
            velocity=f"{jd['max_vel_rad_s']:.6f}",
        )
        ET.SubElement(jt, "dynamics", damping=f"{jd['damping']:.6f}", friction="0.0")

    px, py, pz = dims["pelvis_size_xyz_m"]
    add_link("pelvis", (0, 0, 0), masses["pelvis"], box_inertia(masses["pelvis"], px, py, pz), "box", {"size": f"{px:.6f} {py:.6f} {pz:.6f}"})

    for side, sign in (("left", 1.0), ("right", -1.0)):
        hip_y = sign * dims["hip_offset_y_m"]
        hip_z = dims["hip_offset_z_m"]
        add_link(f"{side}_hip_yaw_link", (0, 0, 0), masses["hip_yaw_link"], sphere_inertia(masses["hip_yaw_link"], 0.04), "sphere", {"radius": "0.036"})
        add_joint(f"{side}_hip_yaw", "pelvis", f"{side}_hip_yaw_link", (0, hip_y, hip_z))

        add_link(f"{side}_hip_roll_link", (0, 0, 0), masses["hip_roll_link"], sphere_inertia(masses["hip_roll_link"], 0.04), "sphere", {"radius": "0.038"})
        add_joint(f"{side}_hip_roll", f"{side}_hip_yaw_link", f"{side}_hip_roll_link", (0, 0, 0))

        th_l, th_r = dims["thigh_length_m"], dims["thigh_radius_m"]
        add_link(f"{side}_thigh_link", (0, 0, -th_l * 0.45), masses["thigh"], cylinder_inertia_z(masses["thigh"], th_r, th_l), "cylinder", {"radius": f"{th_r:.6f}", "length": f"{th_l:.6f}"})
        add_joint(f"{side}_hip_pitch", f"{side}_hip_roll_link", f"{side}_thigh_link", (0, 0, 0))

        sh_l, sh_r = dims["shin_length_m"], dims["shin_radius_m"]
        add_link(f"{side}_shin_link", (0, 0, -sh_l * 0.45), masses["shin"], cylinder_inertia_z(masses["shin"], sh_r, sh_l), "cylinder", {"radius": f"{sh_r:.6f}", "length": f"{sh_l:.6f}"})
        add_joint(f"{side}_knee_pitch", f"{side}_thigh_link", f"{side}_shin_link", (0, 0, -th_l))

        add_link(f"{side}_ankle_pitch_link", (0, 0, 0), masses["ankle_pitch_link"], sphere_inertia(masses["ankle_pitch_link"], 0.025), "sphere", {"radius": "0.024"})
        add_joint(f"{side}_ankle_pitch", f"{side}_shin_link", f"{side}_ankle_pitch_link", (0, 0, -sh_l))

        fl, fw, ft, ff, ah = dims["foot_length_m"], dims["foot_width_m"], dims["foot_thickness_m"], dims["foot_forward_offset_m"], dims["ankle_height_m"]
        add_link(f"{side}_foot_link", (ff, 0, -ah * 0.6), masses["foot"], box_inertia(masses["foot"], fl, fw, ft), "box", {"size": f"{fl:.6f} {fw:.6f} {ft:.6f}"})
        add_joint(f"{side}_ankle_roll", f"{side}_ankle_pitch_link", f"{side}_foot_link", (0, 0, 0))

    add_link("waist_yaw_link", (0, 0, 0.02), masses["waist_yaw_link"], sphere_inertia(masses["waist_yaw_link"], 0.04), "sphere", {"radius": "0.04"})
    add_joint("waist_yaw", "pelvis", "waist_yaw_link", (0, 0, dims["waist_offset_z_m"]))

    tx, ty, tz = dims["torso_size_xyz_m"]
    add_link("torso_link", (0, 0, tz * 0.5), masses["torso"], box_inertia(masses["torso"], tx, ty, tz), "box", {"size": f"{tx:.6f} {ty:.6f} {tz:.6f}"})
    add_joint("waist_pitch", "waist_yaw_link", "torso_link", (0, 0, dims["waist_pitch_offset_z_m"]))

    ua_l, ua_r, fa_l, fa_r = dims["upper_arm_length_m"], dims["upper_arm_radius_m"], dims["forearm_length_m"], dims["forearm_radius_m"]
    fin_l = dims["finger_length_m"]
    for side, sign in (("left", 1.0), ("right", -1.0)):
        add_link(f"{side}_shoulder_pitch_link", (0, 0, 0), masses["shoulder_pitch_link"], sphere_inertia(masses["shoulder_pitch_link"], 0.03), "sphere", {"radius": "0.028"})
        add_joint(f"{side}_shoulder_pitch", "torso_link", f"{side}_shoulder_pitch_link", (0, sign * dims["shoulder_offset_y_m"], dims["shoulder_offset_z_m"]))

        add_link(f"{side}_shoulder_roll_link", (0, 0, 0), masses["shoulder_roll_link"], sphere_inertia(masses["shoulder_roll_link"], 0.03), "sphere", {"radius": "0.028"})
        add_joint(f"{side}_shoulder_roll", f"{side}_shoulder_pitch_link", f"{side}_shoulder_roll_link", (0, 0, 0))

        add_link(f"{side}_upper_arm_link", (0, 0, -ua_l * 0.5), masses["upper_arm"], cylinder_inertia_z(masses["upper_arm"], ua_r, ua_l), "cylinder", {"radius": f"{ua_r:.6f}", "length": f"{ua_l:.6f}"})
        add_joint(f"{side}_shoulder_yaw", f"{side}_shoulder_roll_link", f"{side}_upper_arm_link", (0, 0, 0))

        add_link(f"{side}_forearm_link", (0, 0, -fa_l * 0.5), masses["forearm"], cylinder_inertia_z(masses["forearm"], fa_r, fa_l), "cylinder", {"radius": f"{fa_r:.6f}", "length": f"{fa_l:.6f}"})
        add_joint(f"{side}_elbow_pitch", f"{side}_upper_arm_link", f"{side}_forearm_link", (0, 0, -ua_l))

        add_link(f"{side}_wrist_yaw_link", (0, 0, 0), masses["wrist_yaw_link"], sphere_inertia(masses["wrist_yaw_link"], 0.02), "sphere", {"radius": "0.020"})
        add_joint(f"{side}_wrist_yaw", f"{side}_forearm_link", f"{side}_wrist_yaw_link", (0, 0, -fa_l))

        add_link(f"{side}_hand_palm_link", (0, 0, -0.02), masses["hand_palm"], box_inertia(masses["hand_palm"], 0.045, 0.09, 0.035), "box", {"size": "0.045 0.09 0.035"})
        add_joint(f"{side}_wrist_pitch", f"{side}_wrist_yaw_link", f"{side}_hand_palm_link", (0, 0, 0))

        for ftag, fsign in (("left", 1.0), ("right", -1.0)):
            add_link(f"{side}_finger_{ftag}_link", (0, fsign * 0.006, 0), masses["finger"], box_inertia(masses["finger"], 0.032, 0.012, fin_l), "box", {"size": f"0.032 0.012 {fin_l:.6f}"})
            add_joint(f"{side}_finger_{ftag}", f"{side}_hand_palm_link", f"{side}_finger_{ftag}_link", (0, 0, -0.035 - fin_l * 0.5))

    hr = dims["head_radius_m"]
    add_link("neck_yaw_link", (0, 0, 0.02), 0.1, sphere_inertia(0.1, 0.02), "cylinder", {"radius": "0.022", "length": "0.04"})
    add_joint("neck_yaw", "torso_link", "neck_yaw_link", (0, 0, dims["neck_offset_z_m"]))

    head_mass = masses["head"] - 0.1
    add_link("head_link", (0, 0, hr), head_mass, sphere_inertia(head_mass, hr), "sphere", {"radius": f"{hr:.6f}"})
    add_joint("neck_pitch", "neck_yaw_link", "head_link", (0, 0, 0.04))

    _indent(robot)
    ET.ElementTree(robot).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_paths(out_root: Path | None = None) -> dict[str, Path]:
    """Return the generated-description paths for the default layout or a preset root."""
    if out_root is None:
        root = REPO_ROOT / "description"
        return {
            "mjcf_dir": root / "mjcf",
            "robot_xml": root / "mjcf" / "openbiped.xml",
            "scene_xml": root / "mjcf" / "scene.xml",
            "household_xml": root / "mjcf" / "household_scene.xml",
            "urdf_path": root / "urdf" / "openbiped.urdf",
            "manifest_path": root / "manifest.json",
        }
    root = Path(out_root)
    return {
        "mjcf_dir": root / "mjcf",
        "robot_xml": root / "mjcf" / "openbiped.xml",
        "scene_xml": root / "mjcf" / "scene.xml",
        "household_xml": root / "mjcf" / "household_scene.xml",
        "urdf_path": root / "urdf" / "openbiped.urdf",
        "manifest_path": root / "manifest.json",
    }


def _manifest_key(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def generate_all(spec_path: Path = DEFAULT_SPEC_PATH, out_root: Path | None = None) -> Path:
    """Generate MJCF, URDF, and SHA-256 manifest (repo layout or a preset output root)."""
    spec = load_spec(spec_path)
    paths = artifact_paths(out_root)
    mjcf_dir = paths["mjcf_dir"]
    urdf_path = paths["urdf_path"]
    base = REPO_ROOT if out_root is None else Path(out_root)
    robot_xml, scene_xml = generate_mjcf(spec, mjcf_dir)
    from description.household_scene_gen import generate_household_scene

    household_xml = generate_household_scene(mjcf_dir)
    generate_urdf(spec, urdf_path)

    manifest = {
        "robot": spec["robot"]["name"],
        "version": spec["robot"]["version"],
        "dof": len(spec["joints"]),
        "standing_pelvis_z_m": round(compute_standing_pelvis_z(spec), 6),
        "checksums": {
            _manifest_key(Path(spec_path), base): sha256_file(Path(spec_path)),
            _manifest_key(robot_xml, base): sha256_file(robot_xml),
            _manifest_key(scene_xml, base): sha256_file(scene_xml),
            _manifest_key(household_xml, base): sha256_file(household_xml),
            _manifest_key(urdf_path, base): sha256_file(urdf_path),
        },
    }
    manifest_path = paths["manifest_path"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


if __name__ == "__main__":
    mpath = generate_all()
    print(f"Generated robot descriptions and manifest at {mpath}")
