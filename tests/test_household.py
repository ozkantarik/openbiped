"""Series 2 domestic household chore physics verification tests."""

import json

from cognitive.mcp_server import OpenBipedMCPServer
from control.household_tasks import HouseholdChoreExecutor
from description.generator import REPO_ROOT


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
