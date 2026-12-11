"""Validate generated MJCF, URDF, inertia, symmetry, self-collisions, and SHA-256 manifest."""

from __future__ import annotations

import json
import sys
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from description.generator import (
    DEFAULT_SPEC_PATH,
    REPO_ROOT,
    artifact_paths,
    load_spec,
    sha256_file,
)


def validate_model(spec_path: Path = DEFAULT_SPEC_PATH, out_root: Path | None = None) -> None:
    """Validate a robot preset generated from spec_path (repo layout or an output root)."""
    spec = load_spec(spec_path)
    paths = artifact_paths(out_root)
    manifest_base = REPO_ROOT if out_root is None else Path(out_root)
    manifest_path = paths["manifest_path"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify SHA-256 manifest
    for rel_path, expected_hash in manifest["checksums"].items():
        path = Path(rel_path)
        if not path.is_absolute():
            path = manifest_base / path
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise AssertionError(f"Checksum mismatch for {rel_path}: {actual_hash} != {expected_hash}")

    # 2. Verify URDF mass & positive-definite inertias
    urdf_root = ET.parse(paths["urdf_path"]).getroot()
    urdf_masses = []
    for link in urdf_root.findall("link"):
        iner = link.find("inertial")
        assert iner is not None
        m = float(iner.find("mass").attrib["value"])
        assert m > 0.0
        urdf_masses.append(m)
        inertia = iner.find("inertia").attrib
        ixx, iyy, izz = float(inertia["ixx"]), float(inertia["iyy"]), float(inertia["izz"])
        assert ixx > 0 and iyy > 0 and izz > 0
        assert ixx + iyy > izz and ixx + izz > iyy and iyy + izz > ixx, f"Triangle inequality failed on {link.attrib['name']}"

    expected_mass = spec["robot"]["total_target_mass_kg"]
    assert abs(sum(urdf_masses) - expected_mass) < 1e-4, f"URDF mass {sum(urdf_masses)} != {expected_mass}"

    # 3. Compile MJCF & scene in MuJoCo with zero warnings
    scene_path = paths["scene_xml"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        if caught:
            raise AssertionError(f"MuJoCo emitted warnings: {[str(w.message) for w in caught]}")

    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    assert key_id >= 0, "Missing 'stand' keyframe"
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    # 4. Mass conservation in MuJoCo (worldbody mass = index 0 is 0; sum body_mass[1:] == expected)
    mj_mass = float(np.sum(model.body_mass[1:]))
    assert abs(mj_mass - expected_mass) < 1e-4, f"MJCF mass {mj_mass} != {expected_mass}"
    assert model.nu == len(spec["joints"]), f"Actuator count {model.nu} != {len(spec['joints'])}"

    # 5. Actuator ctrlrange matches spec
    families = spec["actuator_families"]
    for idx, j in enumerate(spec["joints"]):
        peak = families[j["family"]]["peak_torque_nm"]
        lo, hi = model.actuator_ctrlrange[idx]
        assert abs(lo + peak) < 1e-4 and abs(hi - peak) < 1e-4, f"Actuator range mismatch on {j['name']}"

    # 6. Symmetric left/right kinematics at default standing pose
    for side_pair in [("left_foot_site", "right_foot_site"), ("left_hand_site", "right_hand_site")]:
        id_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, side_pair[0])
        id_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, side_pair[1])
        pos_l = data.site_xpos[id_l]
        pos_r = data.site_xpos[id_r]
        assert abs(pos_l[0] - pos_r[0]) < 1e-5, f"X asymmetry: {side_pair}"
        assert abs(pos_l[1] + pos_r[1]) < 1e-5, f"Y asymmetry: {side_pair}"
        assert abs(pos_l[2] - pos_r[2]) < 1e-5, f"Z asymmetry: {side_pair}"

    # Foot soles rest cleanly near z=0
    id_lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_site")
    assert abs(data.site_xpos[id_lf][2]) < 1e-3, f"Foot sole height {data.site_xpos[id_lf][2]} != 0"

    # 7. Zero self-collisions at standing pose (only foot-floor contacts allowed)
    for c_idx in range(data.ncon):
        con = data.contact[c_idx]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
        assert "floor" in (g1, g2), f"Self-collision detected between {g1} and {g2}"

    print(
        f"Validation PASSED [{manifest['robot']}]: mass={mj_mass:.3f} kg, dof={model.nu}, "
        f"foot_z={data.site_xpos[id_lf][2]:.6f} m, contacts={data.ncon} (floor-only)"
    )


def validate_all() -> None:
    """Validate the default Series 2 robot in the repository layout."""
    validate_model(DEFAULT_SPEC_PATH)


if __name__ == "__main__":
    try:
        validate_all()
    except Exception as exc:
        print(f"Validation FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
