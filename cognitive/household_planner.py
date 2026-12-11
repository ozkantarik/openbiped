"""High-level domestic household chore planner for AI / MCP agents using persistent world & registry."""

from __future__ import annotations

from typing import Any

from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY
from control.household_tasks import HouseholdChoreExecutor, serialize_chore_result

CHORE_CATALOG = (
    "pick_and_place_cup",
    "wipe_table_surface",
    "open_drawer",
    "bimanual_carry_laundry",
)


class HouseholdPlanner:
    """Decomposes domestic household task requests into continuous MuJoCo loco-manipulation routines."""

    def __init__(self, executor: HouseholdChoreExecutor | None = None) -> None:
        self.executor = executor or HouseholdChoreExecutor()

    def list_chores(self) -> list[str]:
        return GLOBAL_CHORE_REGISTRY.names() + ["tidy_kitchen"]

    def run_chore(self, chore: str, reset_scene: bool = True) -> dict[str, Any]:
        if chore == "tidy_kitchen":
            results = []
            sequence = ("pick_and_place_cup", "wipe_table_surface", "open_drawer")
            for idx, key in enumerate(sequence):
                entry = GLOBAL_CHORE_REGISTRY.get(key)
                if entry is None:
                    return {"ok": False, "error": f"Missing built-in chore '{key}'"}
                # Reset only on subtask 0 when reset_scene=True; subsequent subtasks persist in ONE continuous physics world!
                res = entry.runner(self.executor, reset_scene=(reset_scene and idx == 0))
                results.append(serialize_chore_result(res))
            snap_end = self.executor.env.snapshot()
            return {
                "ok": all(r["ok"] for r in results) and not self.executor.hal.safety.estopped,
                "chore": "tidy_kitchen",
                "persistent_world": True,
                "final_cup_pos_m": [round(float(v), 4) for v in snap_end.cup_pos],
                "final_sponge_pos_m": [round(float(v), 4) for v in snap_end.sponge_pos],
                "final_drawer_opening_m": round(float(snap_end.drawer_opening_m), 4),
                "subtasks": results,
            }

        entry = GLOBAL_CHORE_REGISTRY.get(chore)
        if entry is None:
            return {
                "ok": False,
                "error": f"Unknown household chore '{chore}'. Available: {self.list_chores()}",
            }
        res = entry.runner(self.executor, reset_scene=reset_scene)
        return serialize_chore_result(res)
