"""Procedural MuJoCo home laundry, ironing, drying rack & wardrobe scene generator."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from description.generator import _indent


def generate_laundry_wardrobe_scene(out_dir: Path) -> Path:
    """Generate description/mjcf/laundry_wardrobe_scene.xml with washer, drying rack, iron, & wardrobe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = ET.Element("mujoco", model="openbiped_laundry_wardrobe_scene")
    ET.SubElement(scene, "include", file="openbiped.xml")
    ET.SubElement(scene, "visual")

    asset = ET.SubElement(scene, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="floor_wood",
        type="2d",
        builtin="checker",
        rgb1="0.89 0.85 0.80",
        rgb2="0.81 0.76 0.70",
        width="512",
        height="512",
    )
    ET.SubElement(asset, "material", name="floor_mat", texture="floor_wood", texrepeat="12 12", reflectance="0.08")

    wb = ET.SubElement(scene, "worldbody")
    ET.SubElement(wb, "light", pos="0.4 0 3.5", dir="0 0 -1", directional="true")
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

    # Central Work Bench / Ironing Board (front edge x = 0.28, top surface z = 0.76, Y [-0.46, +0.46])
    bench = ET.SubElement(wb, "body", name="ironing_board", pos="0.52 0.0 0.0")
    ET.SubElement(
        bench,
        "geom",
        name="board_top",
        type="box",
        pos="-0.02 0.0 0.74",
        size="0.22 0.46 0.02",
        rgba="0.82 0.84 0.88 1",
        contype="1",
        conaffinity="9",
        friction="1.0 0.01 0.001",
    )
    ET.SubElement(
        bench,
        "geom",
        name="board_leg",
        type="box",
        pos="0.04 0.0 0.36",
        size="0.16 0.42 0.36",
        rgba="0.34 0.38 0.46 1",
        contype="1",
        conaffinity="9",
    )
    # Silicone iron rest pad on front right-center zone (x=0.428, y=-0.098, z_top=0.764, clear of wardrobe & FOLD)
    ET.SubElement(
        bench,
        "geom",
        name="iron_rest_pad",
        type="box",
        pos="-0.092 -0.098 0.762",
        size="0.045 0.036 0.002",
        rgba="0.22 0.50 0.55 1",
        contype="1",
        conaffinity="9",
    )

    # Station 1 (+Y Left, y in [+0.225, +0.415]): Front-Load Washing Machine Bay + Spinning Drum + Hinged Door
    washer = ET.SubElement(wb, "body", name="washing_machine", pos="0.54 0.32 0.76")
    # Side walls & back & top roof forming an open bay (bay interior: x=[0.43..0.57], y=[0.20..0.36], z=[0.76..0.89])
    for wname, wpos, wsize in (
        ("washer_wall_l", "-0.02 0.095 0.075", "0.09 0.008 0.075"),
        ("washer_wall_r", "-0.02 -0.095 0.075", "0.09 0.008 0.075"),
        ("washer_wall_back", "0.075 0.0 0.075", "0.008 0.10 0.075"),
        ("washer_roof", "0.00 0.0 0.155", "0.075 0.10 0.008"),
    ):
        ET.SubElement(
            washer,
            "geom",
            name=wname,
            type="box",
            pos=wpos,
            size=wsize,
            rgba="0.90 0.92 0.95 1",
            contype="16",
            conaffinity="9",
        )
    # Visible rotating drum paddle inside washer back
    drum = ET.SubElement(washer, "body", name="washer_drum", pos="0.055 0.0 0.075")
    ET.SubElement(drum, "joint", name="washer_drum_spin", type="hinge", axis="1 0 0", limited="false", damping="0.15")
    ET.SubElement(drum, "inertial", pos="0 0 0", mass="0.3", diaginertia="0.002 0.002 0.002")
    ET.SubElement(drum, "geom", name="drum_ring", type="cylinder", pos="0 0 0", euler="0 1.5708 0", size="0.055 0.008", rgba="0.35 0.45 0.58 1", contype="0", conaffinity="0")
    ET.SubElement(drum, "geom", name="drum_fin", type="box", pos="-0.006 0.032 0.0", size="0.008 0.015 0.006", rgba="0.15 0.65 0.90 1", contype="0", conaffinity="0")

    # Hinged front washer door (hinge at (0.402, 0.332, 0.835): 0 rad = closed across front, -1.35 rad = open outward -X/+Y)
    wdoor = ET.SubElement(washer, "body", name="washer_door", pos="-0.118 0.092 0.075")
    ET.SubElement(wdoor, "joint", name="washer_door_hinge", type="hinge", axis="0 0 1", range="-1.45 0.0", damping="0.9", frictionloss="0.15")
    ET.SubElement(wdoor, "inertial", pos="0 -0.09 0", mass="0.4", diaginertia="0.004 0.004 0.004")
    ET.SubElement(
        wdoor,
        "geom",
        name="washer_door_panel",
        type="box",
        pos="0.0 -0.094 0.0",
        size="0.006 0.078 0.060",
        rgba="0.55 0.78 0.92 0.55",
        contype="8",
        conaffinity="8",
    )
    ET.SubElement(
        wdoor,
        "geom",
        name="washer_handle_stem",
        type="box",
        pos="-0.018 -0.155 0.0",
        size="0.014 0.006 0.010",
        rgba="0.82 0.55 0.14 1",
        contype="8",
        conaffinity="8",
    )
    ET.SubElement(
        wdoor,
        "geom",
        name="washer_handle",
        type="box",
        pos="-0.036 -0.155 0.0",
        size="0.006 0.020 0.022",
        rgba="0.92 0.62 0.15 1",
        contype="8",
        conaffinity="8",
        friction="1.6 0.02 0.001",
    )

    # Overhead Drying Rack Hanger Rail above Left Side (x=0.41, y=+0.32, cradle tray at z=0.95)
    rack = ET.SubElement(wb, "body", name="drying_rack", pos="0.41 0.32 0.95")
    ET.SubElement(rack, "geom", name="rack_post_l", type="cylinder", pos="0.04 0.11 -0.095", size="0.009 0.095", rgba="0.72 0.75 0.80 1", contype="0", conaffinity="0")
    ET.SubElement(rack, "geom", name="rack_post_r", type="cylinder", pos="0.04 -0.11 -0.095", size="0.009 0.095", rgba="0.72 0.75 0.80 1", contype="0", conaffinity="0")
    # Hanging tray cradle with raised front/back lips so draped garment stays physically suspended
    ET.SubElement(rack, "geom", name="drying_bar_base", type="box", pos="-0.01 0.0 0.0", size="0.048 0.095 0.004", rgba="0.78 0.82 0.88 1", contype="1", conaffinity="9", friction="1.4 0.02 0.001")
    ET.SubElement(rack, "geom", name="drying_bar_lip_f", type="box", pos="-0.056 0.0 0.012", size="0.004 0.095 0.012", rgba="0.65 0.72 0.80 1", contype="1", conaffinity="9")
    ET.SubElement(rack, "geom", name="drying_bar_lip_b", type="box", pos="0.038 0.0 0.012", size="0.004 0.095 0.012", rgba="0.65 0.72 0.80 1", contype="1", conaffinity="9")

    # Station 3 (-Y Right, y in [-0.338, -0.162]): Hinged Wardrobe / Closet Cabinet (15.6 cm clear interior width)
    wardrobe = ET.SubElement(wb, "body", name="wardrobe_cabinet", pos="0.51 -0.250 0.76")
    for cname, cpos, csize in (
        ("wardrobe_wall_l", "-0.02 0.086 0.09", "0.09 0.008 0.09"),
        ("wardrobe_wall_r", "-0.02 -0.086 0.09", "0.09 0.008 0.09"),
        ("wardrobe_wall_back", "0.072 0.0 0.09", "0.008 0.094 0.09"),
        ("wardrobe_roof", "-0.02 0.0 0.18", "0.09 0.094 0.008"),
    ):
        ET.SubElement(
            wardrobe,
            "geom",
            name=cname,
            type="box",
            pos=cpos,
            size=csize,
            rgba="0.58 0.42 0.28 1",
            contype="16",
            conaffinity="9",
        )
    # Hinged Wardrobe Door (hinge at right edge (0.392, -0.351, 0.848): 0 rad = closed, +1.40 rad = open outward -X/-Y)
    cdoor = ET.SubElement(wardrobe, "body", name="wardrobe_door", pos="-0.118 -0.086 0.088")
    ET.SubElement(cdoor, "joint", name="wardrobe_door_hinge", type="hinge", axis="0 0 1", range="0.0 1.45", damping="0.9", frictionloss="0.15")
    ET.SubElement(cdoor, "inertial", pos="0 0.08 0", mass="0.45", diaginertia="0.004 0.004 0.004")
    ET.SubElement(
        cdoor,
        "geom",
        name="wardrobe_door_panel",
        type="box",
        pos="0.0 0.086 0.0",
        size="0.006 0.074 0.072",
        rgba="0.66 0.48 0.32 1",
        contype="8",
        conaffinity="8",
    )
    ET.SubElement(
        cdoor,
        "geom",
        name="wardrobe_handle_stem",
        type="box",
        pos="-0.018 0.138 0.0",
        size="0.014 0.006 0.010",
        rgba="0.78 0.68 0.25 1",
        contype="8",
        conaffinity="8",
    )
    ET.SubElement(
        cdoor,
        "geom",
        name="wardrobe_handle",
        type="box",
        pos="-0.036 0.138 0.0",
        size="0.006 0.020 0.022",
        rgba="0.88 0.78 0.32 1",
        contype="8",
        conaffinity="8",
        friction="1.6 0.02 0.001",
    )

    # Dynamic Object 1: Garment / Shirt (`laundry_garment`, starts on left ergonomic zone (0.38, +0.130, 0.784))
    garment = ET.SubElement(wb, "body", name="laundry_garment", pos="0.38 0.130 0.784")
    ET.SubElement(garment, "freejoint", name="garment_joint")
    ET.SubElement(garment, "inertial", pos="0 0 0", mass="0.15", diaginertia="0.0003 0.0003 0.0004")
    ET.SubElement(
        garment,
        "geom",
        name="garment_geom",
        type="box",
        size="0.028 0.024 0.024",
        rgba="0.22 0.52 0.90 1",
        contype="8",
        conaffinity="9",
        friction="1.9 0.02 0.001",
        solref="0.005 1.0",
    )

    # Dynamic Object 2: Steam Iron (`steam_iron`, resting on pad at (0.428, -0.098, 0.774))
    iron = ET.SubElement(wb, "body", name="steam_iron", pos="0.428 -0.098 0.774")
    ET.SubElement(iron, "freejoint", name="iron_joint")
    ET.SubElement(iron, "inertial", pos="0 0 0.018", mass="0.20", diaginertia="0.0003 0.0003 0.0002")
    ET.SubElement(
        iron,
        "geom",
        name="iron_soleplate",
        type="box",
        pos="0 0 0.006",
        size="0.036 0.024 0.008",
        rgba="0.78 0.82 0.88 1",
        contype="8",
        conaffinity="9",
        friction="0.4 0.01 0.001",
    )
    ET.SubElement(
        iron,
        "geom",
        name="iron_handle",
        type="box",
        pos="0 0 0.034",
        size="0.020 0.018 0.020",
        rgba="0.15 0.68 0.72 1",
        contype="8",
        conaffinity="9",
        friction="1.9 0.02 0.001",
    )

    # Dynamic Object 3: Everyday Household Item (`utility_item`, organizer thermos on outer right side (0.365, -0.385, 0.800))
    item = ET.SubElement(wb, "body", name="utility_item", pos="0.365 -0.385 0.800")
    ET.SubElement(item, "freejoint", name="utility_item_joint")
    ET.SubElement(item, "inertial", pos="0 0 0", mass="0.16", diaginertia="0.0002 0.0002 0.00015")
    ET.SubElement(
        item,
        "geom",
        name="utility_item_geom",
        type="cylinder",
        size="0.026 0.040",
        rgba="0.95 0.45 0.15 1",
        contype="8",
        conaffinity="9",
        friction="1.8 0.02 0.001",
        solref="0.005 1.0",
    )

    _indent(scene)
    out_path = out_dir / "laundry_wardrobe_scene.xml"
    ET.ElementTree(scene).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
