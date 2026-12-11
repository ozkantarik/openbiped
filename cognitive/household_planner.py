"""High-level domestic household chore planner for AI / MCP agents."""

from __future__ import annotations

from typing import Any

from control.household_tasks import (
    HouseholdChoreExecutor,
    register_chore,
    serialize_chore_result,
)

__all__ = ["CHORE_CATALOG", "HouseholdPlanner", "register_chore"]

CHORE_CATALOG = (
    "pick_and_place_cup",
    "wipe_table_surface",
    "open_drawer",
    "close_drawer",
    "bimanual_carry_laundry",
)


class HouseholdPlanner:
    """Decomposes domestic household task requests into verified MuJoCo loco-manipulation routines."""

    def __init__(self, executor: HouseholdChoreExecutor | None = None) -> None:
        self.executor = executor or HouseholdChoreExecutor()

    def run_chore(self, chore: str) -> dict[str, Any]:
        dispatch = {
            "pick_and_place_cup": self.executor.run_pick_and_place_cup,
            "wipe_table_surface": self.executor.run_wipe_table,
            "open_drawer": self.executor.run_open_drawer,
            "close_drawer": self.executor.run_close_drawer,
            "bimanual_carry_laundry": self.executor.run_walk_and_bimanual_carry,
        }
        if chore == "tidy_kitchen":
            results = []
            for key in ("pick_and_place_cup", "wipe_table_surface", "open_drawer"):
                results.append(serialize_chore_result(dispatch[key]()))
            return {
                "ok": all(r["ok"] for r in results),
                "chore": "tidy_kitchen",
                "subtasks": results,
            }
        if chore not in dispatch:
            return {
                "ok": False,
                "error": f"Unknown household chore '{chore}'. Available: {list(CHORE_CATALOG) + ['tidy_kitchen']}",
            }
        res = dispatch[chore]()
        return serialize_chore_result(res)
