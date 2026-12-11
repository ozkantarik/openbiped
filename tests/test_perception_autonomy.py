"""Series 3 verification tests for zero-oracle ego-depth perception, active gaze & persistent kitchen chores."""

from __future__ import annotations

import mujoco
import numpy as np

from cognitive.household_planner import HouseholdPlanner
from control.household_tasks import HouseholdChoreExecutor
from control.kinematics import HumanoidKinematics
from description.generator import REPO_ROOT


def test_head_camera_fk_matches_mujoco() -> None:
    kin = HumanoidKinematics()
    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "description" / "mjcf" / "scene.xml"))
    data = mujoco.MjData(model)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_camera_site")
    rng = np.random.default_rng(17)

    for _ in range(5):
        q = np.clip(kin.default_q + rng.uniform(-0.25, 0.25, size=kin.nu), kin.q_min, kin.q_max)
        data.qpos[:3] = [0.0, 0.0, 1.0]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:] = q
        mujoco.mj_forward(model, data)

        p_ana, r_ana = kin.head_camera_pose(q)
        assert np.allclose(p_ana, data.site_xpos[sid] - data.qpos[:3], atol=1e-5)
        assert np.allclose(r_ana, data.site_xmat[sid].reshape(3, 3), atol=1e-5)


def test_zero_oracle_ego_perception_and_yaw_randomized_manipulation() -> None:
    ex = HouseholdChoreExecutor(use_perception=True, sensor_noise=True)
    rng = np.random.default_rng(2026)

    passes = 0
    trials = 4
    perc_errs: list[float] = []
    for seed in range(trials):
        yaw_off = float(np.radians(rng.uniform(-10.0, 10.0)))
        jitter = {
            "cup": (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.04, 0.04))),
            "sponge": (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.04, 0.04))),
        }
        if seed % 2 == 0:
            res = ex.run_pick_and_place_cup(pelvis_yaw_offset_rad=yaw_off, object_jitter=jitter)
        else:
            res = ex.run_wipe_table(pelvis_yaw_offset_rad=yaw_off, object_jitter=jitter)
        passes += int(res.success)
        if res.metrics.get("perception_err_m", 0.0) > 0.0:
            perc_errs.append(res.metrics["perception_err_m"])

    assert passes / trials >= 0.75, f"Randomized perception autonomy pass rate too low: {passes}/{trials}"
    if perc_errs:
        assert float(np.mean(perc_errs)) < 0.025, f"Mean 3D ego-depth error too high: {np.mean(perc_errs):.4f} m"


def test_persistent_tidy_kitchen_single_world() -> None:
    hp = HouseholdPlanner()
    res = hp.run_chore("tidy_kitchen")
    assert res["ok"] is True, f"tidy_kitchen failed: {res}"
    assert res["persistent_world"] is True
    assert res["final_drawer_opening_m"] >= 0.07
    assert res["final_cup_pos_m"][2] >= 0.76, f"Cup fell off counter: {res['final_cup_pos_m']}"
    for sub in res["subtasks"]:
        assert sub["ok"] is True
        assert sub["max_tilt_deg"] < 12.0
    assert not hp.executor.hal.safety.estopped
