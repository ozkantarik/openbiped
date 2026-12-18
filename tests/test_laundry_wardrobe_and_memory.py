"""Physics & cognitive verification tests for Laundry/Drying, Ironing, Wardrobe & Spatial Memory."""

from __future__ import annotations

import json
from pathlib import Path

from cognitive.household_planner import HouseholdPlanner
from cognitive.mcp_server import OpenBipedMCPServer
from cognitive.spatial_memory import SpatialMemory, canonical_item_name
from control.laundry_wardrobe_tasks import LaundryWardrobeExecutor
from description.generator import REPO_ROOT
from viz.live_studio import export_replay_json


def test_spatial_memory_multilingual_and_persistence(tmp_path: Path) -> None:
    db = tmp_path / "spatial_memory.json"
    mem = SpatialMemory(store_path=db)

    assert canonical_item_name("Gömlek") == "laundry_garment"
    assert canonical_item_name("kıyafet") == "laundry_garment"
    assert canonical_item_name("shirt") == "laundry_garment"
    assert canonical_item_name("Eşya") == "utility_item"
    assert canonical_item_name("termos") == "utility_item"

    mem.remember(
        "laundry_garment",
        "clothing",
        "wardrobe_shelf",
        [0.44, -0.25, 0.79],
        door_joint="wardrobe_door_hinge",
        stored_at_s=3.5,
        notes="Pressed and folded",
    )
    mem.remember("utility_item", "item", "right_organizer_shelf", [0.365, -0.385, 0.80], stored_at_s=3.6)

    assert db.is_file()
    mem2 = SpatialMemory(store_path=db)
    rec_shirt = mem2.recall("gömleği getir")
    assert rec_shirt is not None
    assert rec_shirt.item_name == "laundry_garment"
    assert rec_shirt.door_joint == "wardrobe_door_hinge"
    assert rec_shirt.location_id == "wardrobe_shelf"

    rec_item = mem2.recall("eşya")
    assert rec_item is not None
    assert rec_item.item_name == "utility_item"
    assert rec_item.door_joint is None

    assert mem2.summary() == mem2.all_records()
    assert "laundry_garment" in mem2.summary()
    mem2.clear()
    assert not db.is_file()


def test_laundry_wardrobe_presets_physics() -> None:
    ex = LaundryWardrobeExecutor()

    wash = ex.run_wash_and_hang_laundry(plot_path=REPO_ROOT / "artifacts" / "preset_wash_hang.png")
    assert wash.success, f"Wash & hang failed: {wash}"
    assert wash.metrics["washer_door_open_rad"] >= 0.60
    assert wash.metrics["washer_loaded_x_m"] >= 0.405
    assert wash.metrics["washer_loaded_y_m"] >= 0.21
    assert wash.metrics["drum_spin_rad"] >= 4.0
    assert wash.metrics["rack_hang_z_m"] >= 0.945

    iron = ex.run_iron_garment(plot_path=REPO_ROOT / "artifacts" / "preset_iron.png")
    assert iron.success, f"Ironing failed: {iron}"
    assert iron.metrics["iron_grip_n"] >= 5.0
    assert iron.metrics["iron_stroke_m"] >= 0.06
    assert iron.metrics["iron_parked_z_m"] >= 0.76

    fold = ex.run_fold_and_store_wardrobe(plot_path=REPO_ROOT / "artifacts" / "preset_fold_wardrobe.png")
    assert fold.success, f"Fold & wardrobe failed: {fold}"
    assert fold.metrics["wardrobe_door_open_rad"] >= 0.60
    assert fold.metrics["stored_x_m"] >= 0.405
    assert fold.metrics["memory_entries"] >= 2.0

    fetch_shirt = ex.run_fetch_remembered_item(
        "gömlek", plot_path=REPO_ROOT / "artifacts" / "preset_fetch_shirt.png", reset_scene=False
    )
    assert fetch_shirt.success, f"Fetch remembered shirt failed: {fetch_shirt}"
    assert fetch_shirt.metrics["memory_hit"] == 1.0
    assert fetch_shirt.metrics["delivery_displacement_m"] >= 0.12
    assert fetch_shirt.metrics["handover_z_m"] >= 0.84

    ex.run_fold_and_store_wardrobe(reset_scene=True)
    fetch_item = ex.run_fetch_remembered_item(
        "eşya", plot_path=REPO_ROOT / "artifacts" / "preset_fetch_item.png", reset_scene=False
    )
    assert fetch_item.success, f"Fetch remembered item failed: {fetch_item}"
    assert fetch_item.metrics["memory_hit"] == 1.0
    assert fetch_item.metrics["delivery_displacement_m"] >= 0.12
    assert fetch_item.metrics["handover_z_m"] >= 0.84

    tour = ex.run_home_walk_and_laundry(plot_path=REPO_ROOT / "artifacts" / "preset_home_walk_laundry.png")
    assert tour.success, f"Home corridor walk + laundry failed: {tour}"
    assert tour.metrics["corridor_walk_m"] >= 0.70
    assert tour.metrics["washer_door_open_rad"] >= 0.60
    assert tour.metrics["rack_hang_z_m"] >= 0.945


def test_mcp_and_planner_laundry_wardrobe_dispatch() -> None:
    planner = HouseholdPlanner()
    chores = planner.list_chores()
    for expected in (
        "home_walk_and_laundry",
        "wash_and_hang_laundry",
        "iron_garment",
        "fold_and_store_wardrobe",
        "fetch_remembered_item",
        "tidy_and_memorize",
        "prepare_meal_utensil",
        "scrub_and_squeegee_clean",
    ):
        assert expected in chores

    srv = OpenBipedMCPServer()
    tools = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"run_household_chore", "query_spatial_memory"}.issubset(names)

    r1 = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "run_household_chore", "arguments": {"chore": "iron_garment"}},
        }
    )
    assert not r1["result"]["isError"]
    p1 = json.loads(r1["result"]["content"][0]["text"])
    assert p1["ok"] is True

    r_mem = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "query_spatial_memory", "arguments": {"query": "kıyafet"}},
        }
    )
    pmem = json.loads(r_mem["result"]["content"][0]["text"])
    assert pmem["ok"] is True and pmem["found"] is True

    r_mem_all = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "query_spatial_memory", "arguments": {}},
        }
    )
    pmem_all = json.loads(r_mem_all["result"]["content"][0]["text"])
    assert pmem_all["ok"] is True and "laundry_garment" in pmem_all["records"]


def test_live_studio_laundry_scene_replay_export(tmp_path: Path) -> None:
    out = export_replay_json(tmp_path / "iron_replay.json", chore="iron_garment", sample_hz=10.0)
    assert out.is_file()
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["result"]["ok"] is True
    assert rep["schema"]["nu"] == 32
    assert len(rep["frames"]) >= 15
