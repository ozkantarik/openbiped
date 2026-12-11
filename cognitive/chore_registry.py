"""Plugin registry & @register_chore SDK for community domestic household chores."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from control.household_tasks import ChoreResult, HouseholdChoreExecutor


class BaseChore(ABC):
    """Base interface for pluggable OpenBiped household chores."""

    name: str = "unnamed_chore"
    description: str = ""

    @abstractmethod
    def run(
        self,
        executor: HouseholdChoreExecutor,
        plot_path: Path | None = None,
        reset_scene: bool = True,
    ) -> ChoreResult:
        """Execute closed-loop chore and return verified ChoreResult."""


@dataclass
class ChoreEntry:
    name: str
    description: str
    runner: Callable[..., ChoreResult]


class ChoreRegistry:
    """Global registry supporting @register_chore decorators and setuptools entry points."""

    def __init__(self) -> None:
        self._chores: dict[str, ChoreEntry] = {}
        self._entry_points_loaded = False

    def register(
        self,
        name: str,
        description: str,
        fn: Callable[..., ChoreResult] | type[BaseChore],
    ) -> None:
        if isinstance(fn, type) and issubclass(fn, BaseChore):
            inst = fn()
            runner = inst.run
        else:
            runner = fn  # type: ignore[assignment]
        self._chores[name] = ChoreEntry(name=name, description=description, runner=runner)

    def load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        try:
            eps = metadata.entry_points(group="openbiped.chores")
        except Exception:
            return
        for ep in eps:
            try:
                loaded = ep.load()
                if isinstance(loaded, type) and issubclass(loaded, BaseChore):
                    self.register(getattr(loaded, "name", ep.name), getattr(loaded, "description", ""), loaded)
                elif callable(loaded) and ep.name not in self._chores:
                    self.register(ep.name, getattr(loaded, "__doc__", "") or f"Plugin chore: {ep.name}", loaded)
            except Exception:
                continue

    def names(self) -> list[str]:
        self.load_entry_points()
        return list(self._chores.keys())

    def catalog(self) -> list[dict[str, Any]]:
        self.load_entry_points()
        return [{"name": c.name, "description": c.description} for c in self._chores.values()]

    def get(self, name: str) -> ChoreEntry | None:
        self.load_entry_points()
        return self._chores.get(name)


GLOBAL_CHORE_REGISTRY = ChoreRegistry()


def register_chore(name: str, description: str = "") -> Callable[[Any], Any]:
    """Decorator to register a new household chore function or BaseChore class into CLI, MCP & benchmarks."""

    def _decorator(obj: Any) -> Any:
        GLOBAL_CHORE_REGISTRY.register(name, description or (obj.__doc__ or ""), obj)
        return obj

    return _decorator
