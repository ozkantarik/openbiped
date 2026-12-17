"""Episodic spatial object memory mapping stored household items & clothes to 3D locations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Multilingual/semantic aliases so Turkish & English voice/LLM requests resolve deterministically
ITEM_ALIASES: dict[str, tuple[str, ...]] = {
    "laundry_garment": (
        "laundry_garment",
        "garment",
        "shirt",
        "clothes",
        "clothing",
        "kiyafet",
        "kıyafet",
        "gomlek",
        "gömlek",
        "gomleg",
        "gömleğ",
        "camasir",
        "çamaşır",
        "elbise",
    ),
    "utility_item": (
        "utility_item",
        "item",
        "object",
        "organizer",
        "esya",
        "eşya",
        "urun",
        "ürün",
        "thermos",
        "termos",
        "box",
        "kutu",
    ),
    "household_cup": (
        "household_cup",
        "cup",
        "mug",
        "kupa",
        "fincan",
        "bardak",
        "bardag",
        "bardağ",
    ),
    "cleaning_sponge": (
        "cleaning_sponge",
        "sponge",
        "sunger",
        "sünger",
    ),
    "laundry_box": (
        "laundry_box",
        "parcel",
        "basket",
        "sepet",
        "paket",
    ),
}


def canonical_item_name(query: str) -> str:
    """Resolve English/Turkish item alias to canonical MuJoCo/memory key."""
    q = query.strip().lower().replace("\u0307", "").replace("ı", "i")
    for canon, aliases in ITEM_ALIASES.items():
        if q == canon or q in aliases or any(a.replace("ı", "i") in q for a in aliases):
            return canon
    return q.replace(" ", "_")


@dataclass
class MemoryEntry:
    """Single episodic placement record created when OpenBiped stores an item."""

    item_name: str
    category: str
    location_id: str
    world_pos: list[float]
    door_joint: str | None = None
    stored_at_s: float = 0.0
    notes: str = ""


class SpatialMemory:
    """Persistent spatial memory tracking where OpenBiped stored clothes & household objects."""

    def __init__(self, store_path: Path | None = None) -> None:
        self.store_path = store_path
        self._records: dict[str, MemoryEntry] = {}
        if store_path is not None and store_path.is_file():
            self.load(store_path)

    def remember(
        self,
        item_name: str,
        category: str,
        location_id: str,
        world_pos: list[float] | tuple[float, float, float],
        door_joint: str | None = None,
        stored_at_s: float = 0.0,
        notes: str = "",
    ) -> MemoryEntry:
        canon = canonical_item_name(item_name)
        entry = MemoryEntry(
            item_name=canon,
            category=category,
            location_id=location_id,
            world_pos=[round(float(v), 4) for v in world_pos],
            door_joint=door_joint,
            stored_at_s=round(float(stored_at_s), 3),
            notes=notes,
        )
        self._records[canon] = entry
        if self.store_path is not None:
            self.save(self.store_path)
        return entry

    def recall(self, query: str) -> MemoryEntry | None:
        canon = canonical_item_name(query)
        return self._records.get(canon)

    def all_records(self) -> dict[str, dict[str, Any]]:
        return {k: asdict(v) for k, v in sorted(self._records.items())}

    def summary(self) -> dict[str, dict[str, Any]]:
        """Return serialized memory entries keyed by canonical item name."""
        return self.all_records()

    def clear(self) -> None:
        self._records.clear()
        if self.store_path is not None and self.store_path.is_file():
            self.store_path.unlink()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.all_records(), indent=2), encoding="utf-8")

    def load(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self._records = {k: MemoryEntry(**v) for k, v in raw.items()}
