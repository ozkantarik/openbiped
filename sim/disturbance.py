"""Programmable external wrench and impulse push disturbance generator."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PushEvent:
    """External force/torque pulse applied to a robot body in world coordinates."""

    start_s: float
    duration_s: float
    force_xyz: tuple[float, float, float]
    torque_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_name: str = "torso_link"

    def is_active(self, t_s: float) -> bool:
        return self.start_s <= t_s < (self.start_s + self.duration_s)


@dataclass
class DisturbanceScheduler:
    """Applies scheduled external pushes during a simulation rollout."""

    events: list[PushEvent] = field(default_factory=list)

    def active_wrenches(self, t_s: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
        """Return summed force/torque wrench per body name at time t_s."""
        out: dict[str, list[float]] = {}
        for ev in self.events:
            if ev.is_active(t_s):
                acc = out.setdefault(ev.body_name, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                for i in range(3):
                    acc[i] += ev.force_xyz[i]
                    acc[i + 3] += ev.torque_xyz[i]
        return {
            b: ((v[0], v[1], v[2]), (v[3], v[4], v[5]))
            for b, v in out.items()
        }
