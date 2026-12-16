"""Procedural MuJoCo domestic household scene generator for Series 2 chores."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from description.generator import _indent


def generate_household_scene(out_dir: Path) -> Path:
    """Generate description/mjcf/household_scene.xml with kitchen counter, mug, sponge, drawer, and laundry box."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = ET.Element("mujoco", model="openbiped_household_scene")
    ET.SubElement(scene, "include", file="openbiped.xml")
    ET.SubElement(scene, "visual")

    asset = ET.SubElement(scene, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="floor_tile",
        type="2d",
        builtin="checker",
        rgb1="0.91 0.89 0.86",
        rgb2="0.83 0.80 0.76",
        width="512",
        height="512",
    )
    ET.SubElement(asset, "material", name="floor_mat", texture="floor_tile", texrepeat="12 12", reflectance="0.08")

    wb = ET.SubElement(scene, "worldbody")
    ET.SubElement(wb, "light", pos="0.5 0 3.5", dir="0 0 -1", directional="true")
    ET.SubElement(
        wb,
        "geom",
        name="floor",
        type="plane",
        size="25 25 0.05",
        material="floor_mat",
        contype="1",
        conaffinity="9",
        friction="1.0 0.005 0.0001",
    )

    # Kitchen counter placed in front of robot (front edge at x = 0.28 m, top surface at z = 0.76 m)
    counter = ET.SubElement(wb, "body", name="kitchen_counter", pos="0.54 0.0 0.0")
    ET.SubElement(
        counter,
        "geom",
        name="counter_top",
        type="box",
        pos="0.0 0.0 0.74",
        size="0.26 0.50 0.02",
        rgba="0.72 0.62 0.50 1",
        contype="1",
        conaffinity="9",
        friction="1.0 0.01 0.001",
    )
    ET.SubElement(
        counter,
        "geom",
        name="counter_base",
        type="box",
        pos="0.04 0.0 0.36",
        size="0.20 0.46 0.36",
        rgba="0.50 0.44 0.38 1",
        contype="1",
        conaffinity="9",
    )
    # Serving tray marker on counter (y in [-0.142, -0.038], clear of laundry_box & mug)
    ET.SubElement(
        counter,
        "geom",
        name="serving_tray",
        type="box",
        pos="-0.15 -0.090 0.762",
        size="0.065 0.052 0.002",
        rgba="0.20 0.55 0.45 1",
        contype="1",
        conaffinity="9",
    )

    # Articulated Sliding Drawer mounted under right side of counter
    drawer = ET.SubElement(wb, "body", name="kitchen_drawer", pos="0.41 -0.18 0.68")
    ET.SubElement(
        drawer,
        "joint",
        name="drawer_slide",
        type="slide",
        axis="-1 0 0",
        range="0.0 0.22",
        damping="2.5",
        frictionloss="0.6",
    )
    ET.SubElement(
        drawer,
        "inertial",
        pos="0 0 0",
        mass="1.0",
        diaginertia="0.01 0.01 0.01",
    )
    # 5-plate physical drawer tray (contype=16, conaffinity=8: holds objects/interacts with fingers, ignores counter)
    for wname, wpos, wsize in (
        ("drawer_bottom", "0.0 0.0 -0.031", "0.10 0.12 0.004"),
        ("drawer_front", "-0.096 0.0 0.0", "0.004 0.12 0.035"),
        ("drawer_back", "0.096 0.0 0.0", "0.004 0.12 0.035"),
        ("drawer_left", "0.0 0.116 0.0", "0.10 0.004 0.035"),
        ("drawer_right", "0.0 -0.116 0.0", "0.10 0.004 0.035"),
    ):
        ET.SubElement(
            drawer,
            "geom",
            name=wname,
            type="box",
            pos=wpos,
            size=wsize,
            rgba="0.60 0.52 0.42 1",
            contype="16",
            conaffinity="8",
            friction="1.0 0.01 0.001",
        )
    # T-bar drawer handle (narrow stem + 3.6cm front flange; 8.4cm open jaws clear flange and lock behind it)
    ET.SubElement(
        drawer,
        "geom",
        name="drawer_handle_stem",
        type="box",
        pos="-0.118 0.0 0.0",
        size="0.020 0.008 0.014",
        rgba="0.85 0.75 0.25 1",
        contype="8",
        conaffinity="8",
        friction="1.6 0.02 0.001",
    )
    ET.SubElement(
        drawer,
        "geom",
        name="drawer_handle",
        type="box",
        pos="-0.144 0.0 0.0",
        size="0.008 0.020 0.022",
        rgba="0.90 0.78 0.28 1",
        contype="8",
        conaffinity="8",
        friction="1.6 0.02 0.001",
    )

    # Dynamic Object 1: Ceramic Mug / Cup on counter (z_center = 0.76 + 0.045 = 0.805)
    cup = ET.SubElement(wb, "body", name="household_cup", pos="0.39 -0.175 0.805")
    ET.SubElement(cup, "freejoint", name="cup_joint")
    ET.SubElement(cup, "inertial", pos="0 0 0", mass="0.18", diaginertia="0.0002 0.0002 0.00015")
    ET.SubElement(
        cup,
        "geom",
        name="cup_geom",
        type="cylinder",
        size="0.028 0.045",
        rgba="0.85 0.22 0.20 1",
        contype="8",
        conaffinity="9",
        friction="1.8 0.02 0.001",
        solref="0.005 1.0",
    )

    # Dynamic Object 2: Cleaning Sponge on left side of counter (z_center = 0.76 + 0.016 = 0.776, clear of laundry_box)
    sponge = ET.SubElement(wb, "body", name="cleaning_sponge", pos="0.39 0.205 0.776")
    ET.SubElement(sponge, "freejoint", name="sponge_joint")
    ET.SubElement(sponge, "inertial", pos="0 0 0", mass="0.10", diaginertia="0.0001 0.0001 0.0001")
    ET.SubElement(
        sponge,
        "geom",
        name="sponge_geom",
        type="box",
        size="0.038 0.038 0.016",
        rgba="0.95 0.80 0.15 1",
        contype="8",
        conaffinity="9",
        friction="0.6 0.01 0.001",
    )

    # Dynamic Object 3: Bimanual Laundry / Parcel Box on counter center-left (y in [-0.033, +0.117])
    laundry = ET.SubElement(wb, "body", name="laundry_box", pos="0.39 0.042 0.81")
    ET.SubElement(laundry, "freejoint", name="laundry_joint")
    ET.SubElement(laundry, "inertial", pos="0 0 0", mass="0.35", diaginertia="0.0015 0.0015 0.0015")
    ET.SubElement(
        laundry,
        "geom",
        name="laundry_geom",
        type="box",
        size="0.065 0.075 0.050",
        rgba="0.25 0.55 0.88 1",
        contype="8",
        conaffinity="9",
        friction="1.8 0.02 0.001",
        solref="0.005 1.0",
    )

    _indent(scene)
    out_path = out_dir / "household_scene.xml"
    ET.ElementTree(scene).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
