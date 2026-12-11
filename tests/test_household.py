"""Series 2 domestic household chore physics verification tests."""

import json

import mujoco
import numpy as np

from cognitive.mcp_server import OpenBipedMCPServer
from control.household_tasks import CHORE_REGISTRY, R_PALM_FORWARD, HouseholdChoreExecutor
from description.generator import REPO_ROOT
from sim.domain_rand import sim2real_stress_randomizer
from sim.household_env import HouseholdSimEnv


def test_household_chores_physics() -> None:
    ex = HouseholdChoreExecutor()

    cup = ex.run_pick_and_place_cup(plot_path=REPO_ROOT / "artifacts" / "series2_pick_place.png")
    assert cup.success, f"Cup pick & place failed: {cup}"
    assert cup.metrics["cup_lift_m"] >= 0.05
    assert cup.metrics["cup_lateral_transport_m"] >= 0.075

    wipe = ex.run_wipe_table(plot_path=REPO_ROOT / "artifacts" / "series2_wipe_table.png")
    assert wipe.success, f"Wipe table failed: {wipe}"
    assert wipe.metrics["sponge_wipe_displacement_m"] >= 0.06

    drawer = ex.run_open_drawer(plot_path=REPO_ROOT / "artifacts" / "series2_open_drawer.png")
    assert drawer.success, f"Open drawer failed: {drawer}"
    assert drawer.metrics["drawer_opening_m"] >= 0.07

    bimanual = ex.run_walk_and_bimanual_carry(plot_path=REPO_ROOT / "artifacts" / "series2_bimanual_carry.png")
    assert bimanual.success, f"Bimanual carry failed: {bimanual}"
    assert bimanual.metrics["approach_walk_x_m"] >= 0.06
    assert bimanual.metrics["laundry_lift_m"] >= 0.05


def test_close_drawer_physics() -> None:
    assert "close_drawer" in CHORE_REGISTRY
    ex = HouseholdChoreExecutor()
    res = ex.run_close_drawer(plot_path=REPO_ROOT / "artifacts" / "series2_close_drawer.png")
    assert res.success, f"Close drawer failed: {res}"
    assert res.metrics["drawer_initial_opening_m"] >= 0.14
    assert res.metrics["drawer_final_opening_m"] <= 0.02
    assert res.metrics["drawer_opening_m"] <= 0.02
    assert res.max_tilt_deg < 10.0
    assert res.metrics["self_collision_steps"] == 0.0


def test_close_drawer_sim2real_stress() -> None:
    for scale in (0.65, 1.30):
        env = HouseholdSimEnv(
            domain_randomizer=sim2real_stress_randomizer(seed=0, friction_range=(scale, scale))
        )
        res = HouseholdChoreExecutor(env=env).run_close_drawer()
        assert res.success, f"Close drawer failed at friction scale {scale}: {res}"
        assert res.metrics["drawer_final_opening_m"] <= 0.02
        assert res.max_tilt_deg < 10.0


def test_close_drawer_depth_camera_alignment() -> None:
    ex = HouseholdChoreExecutor()
    snap = ex.env.reset(pelvis_x_offset=-0.10, drawer_opening_m=0.17)
    front_x = float(snap.drawer_handle_pos[0] - 0.008)
    q_cur = ex.kin.default_q.copy()
    ex._set_gripper(q_cur, "right", 0.005)
    p_align = ex._world_to_pelvis(snap, np.array([front_x - 0.035, -0.18, 0.68]))
    q_align = ex._plan_arm_pose(q_cur, "right", p_align, R_PALM_FORWARD, waist_pitch=0.30)
    ex._set_gripper(q_align, "right", 0.005)
    ex.env.engine.data.qpos[7 : 7 + ex.kin.nu] = q_align
    mujoco.mj_forward(ex.env.engine.model, ex.env.engine.data)

    estimate = ex.env.make_depth_camera(site_name="right_hand_site").locate_drawer_handle()
    assert estimate is not None
    # Median depth hit sits on the flange front face, centered on the handle.
    assert abs(float(estimate[0]) - front_x) < 0.01
    assert abs(float(estimate[1]) - float(snap.drawer_handle_pos[1])) < 0.01
    assert abs(float(estimate[2]) - float(snap.drawer_handle_pos[2])) < 0.01


def test_mcp_close_drawer_dispatch() -> None:
    srv = OpenBipedMCPServer()
    resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "run_household_chore", "arguments": {"chore": "close_drawer"}},
        }
    )
    assert not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["chore"] == "close_drawer"
    assert payload["metrics"]["drawer_final_opening_m"] <= 0.02
    assert payload["max_tilt_deg"] < 10.0


def test_mcp_household_chore_dispatch() -> None:
    srv = OpenBipedMCPServer()
    tools = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert any(t["name"] == "run_household_chore" for t in tools["result"]["tools"])

    resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "run_household_chore", "arguments": {"chore": "open_drawer"}},
        }
    )
    assert not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["metrics"]["drawer_opening_m"] >= 0.07
