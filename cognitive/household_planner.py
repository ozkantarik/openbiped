"""High-level domestic household chore planner for AI / MCP agents using persistent world & registry."""

from __future__ import annotations

from typing import Any

from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY
from cognitive.spatial_memory import SpatialMemory
from control.household_tasks import HouseholdChoreExecutor, serialize_chore_result

CHORE_CATALOG = (
    "pick_and_place_cup",
    "wipe_table_surface",
    "open_drawer",
    "bimanual_carry_laundry",
    "wash_and_hang_laundry",
    "iron_garment",
    "fold_and_store_wardrobe",
    "fetch_remembered_item",
)

LAUNDRY_WARDROBE_CHORES = {
    "wash_and_hang_laundry",
    "iron_garment",
    "fold_and_store_wardrobe",
    "fetch_remembered_item",
    "home_walk_and_laundry",
    "tidy_and_memorize",
}
EXTENSION_CHORES = {
    "prepare_meal_utensil",
    "scrub_and_squeegee_clean",
    "carry_utility_caddy",
}


class HouseholdPlanner:
    """Decomposes domestic household task requests into continuous MuJoCo loco-manipulation routines."""

    def __init__(self, executor: HouseholdChoreExecutor | None = None, memory: SpatialMemory | None = None) -> None:
        self.executor = executor or HouseholdChoreExecutor()
        self.spatial_memory = memory or SpatialMemory()
        self._laundry_executor: Any = None

    def _ensure_registered(self) -> None:
        import control.extension_chores  # noqa: F401
        import control.household_tasks  # noqa: F401
        import control.laundry_wardrobe_tasks  # noqa: F401

    def _get_laundry_executor(self) -> Any:
        from control.laundry_wardrobe_tasks import LaundryWardrobeExecutor

        if isinstance(self.executor, LaundryWardrobeExecutor):
            return self.executor
        if self._laundry_executor is None:
            self._laundry_executor = LaundryWardrobeExecutor(memory=self.spatial_memory)
        return self._laundry_executor

    def list_chores(self) -> list[str]:
        self._ensure_registered()
        return GLOBAL_CHORE_REGISTRY.names() + ["tidy_kitchen", "tidy_and_memorize"]

    def run_chore(self, chore: str, reset_scene: bool = True, item: str | None = None) -> dict[str, Any]:
        self._ensure_registered()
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

        if chore == "tidy_and_memorize":
            lex = self._get_laundry_executor()
            steps = [
                ("wash_and_hang_laundry", {}),
                ("iron_garment", {}),
                ("fold_and_store_wardrobe", {}),
                ("fetch_remembered_item", {"item": item or "laundry_garment"}),
            ]
            subtasks = []
            for idx, (cname, kwargs) in enumerate(steps):
                entry = GLOBAL_CHORE_REGISTRY.get(cname)
                if entry is None:
                    return {"ok": False, "error": f"Missing chore '{cname}'"}
                do_reset = (reset_scene and idx == 0) if cname != "fetch_remembered_item" else False
                res = entry.runner(lex, reset_scene=do_reset, **kwargs)
                subtasks.append(serialize_chore_result(res))
            return {
                "ok": all(r["ok"] for r in subtasks) and not lex.hal.safety.estopped,
                "chore": "tidy_and_memorize",
                "persistent_world": True,
                "memory_records": lex.memory.summary(),
                "subtasks": subtasks,
            }

        if chore in LAUNDRY_WARDROBE_CHORES:
            target_exec = self._get_laundry_executor()
        elif chore in EXTENSION_CHORES:
            from control.extension_chores import ExtensionModuleExecutor

            target_exec = ExtensionModuleExecutor(env=self.executor.env, hal=self.executor.hal)
        else:
            target_exec = self.executor
        entry = GLOBAL_CHORE_REGISTRY.get(chore)
        if entry is None:
            return {
                "ok": False,
                "error": f"Unknown household chore '{chore}'. Available: {self.list_chores()}",
            }
        kwargs: dict[str, Any] = {"reset_scene": reset_scene}
        if chore == "fetch_remembered_item" and item is not None:
            kwargs["item"] = item
        res = entry.runner(target_exec, **kwargs)
        return serialize_chore_result(res)
