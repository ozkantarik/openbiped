"""Minimal contributor template: add a custom OpenBiped household chore in ~35 lines.

Run directly:
    PYTHONPATH=. python examples/chore_template.py
Or register via pyproject.toml entry-point group `openbiped.chores` so it automatically
appears in `openbiped chore list`, `OpenBipedMCPServer` tools/list, and benchmarks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY, register_chore
from control.household_tasks import R_PALM_FORWARD, ChoreResult, HouseholdChoreExecutor


@register_chore(
    name="wave_hello",
    description="Perceive scene with head gaze, raise right hand toward user, and wave while balancing.",
)
def run_wave_hello(
    executor: HouseholdChoreExecutor,
    plot_path: Path | None = None,
    reset_scene: bool = True,
) -> ChoreResult:
    _ = plot_path
    snap = executor.reset_or_continue(reset_scene=reset_scene)
    stats = {"max_tilt_deg": 0.0, "min_pelvis_z_m": float(snap.robot_obs.pelvis_pos[2])}

    q0 = snap.robot_obs.q.copy()
    p_wave_a = np.array([0.28, -0.22, 0.34], dtype=np.float64)
    p_wave_b = np.array([0.28, -0.10, 0.36], dtype=np.float64)

    q_a = executor._plan_arm_pose(q0, "right", p_wave_a, R_PALM_FORWARD, waist_pitch=0.0)
    q_b = executor._plan_arm_pose(q_a, "right", p_wave_b, R_PALM_FORWARD, waist_pitch=0.0)

    snap = executor._run_interpolated_phase(snap, q0, q_a, 0.45, com_x_offset_m=0.015, stats=stats)
    snap = executor._run_interpolated_phase(snap, q_a, q_b, 0.40, com_x_offset_m=0.015, stats=stats)
    snap = executor._run_interpolated_phase(snap, q_b, q_a, 0.40, com_x_offset_m=0.015, stats=stats)
    snap = executor._run_interpolated_phase(snap, q_a, q0, 0.45, com_x_offset_m=0.015, stats=stats)

    ok = stats["max_tilt_deg"] < 12.0 and stats["min_pelvis_z_m"] > 0.65
    return ChoreResult(
        chore_name="wave_hello",
        success=ok,
        duration_s=float(snap.time_s),
        min_pelvis_z_m=stats["min_pelvis_z_m"],
        max_tilt_deg=stats["max_tilt_deg"],
        metrics={"wave_cycles": 1.0},
    )


if __name__ == "__main__":
    print("Registered chores:", [c["name"] for c in GLOBAL_CHORE_REGISTRY.catalog()])
    ex = HouseholdChoreExecutor()
    res = GLOBAL_CHORE_REGISTRY.get("wave_hello").runner(ex)  # type: ignore[union-attr]
    print("Result:", res)
