"""OB-QR-54 quick-release extension module registry (Tool-Tag CAN ID, SELV power, inertia & TCP offsets)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExtensionModuleSpec:
    """Standardized electrical + mechanical specification for one hot-swappable wrist toolhead."""

    module_id: str
    tool_can_id: int
    category: str
    name: str
    mass_kg: float
    tcp_offset_m: tuple[float, float, float]
    selv_voltage_v: float
    max_current_a: float
    forearm_bypass_required: bool
    stl_rel_path: str
    description: str


EXTENSION_MODULES: dict[str, ExtensionModuleSpec] = {
    "parallel_gripper": ExtensionModuleSpec(
        module_id="parallel_gripper",
        tool_can_id=0x21,
        category="core",
        name="OB-QR-54 Module #0: 2-Finger Parallel Jaw Gripper",
        mass_kg=0.32,
        tcp_offset_m=(0.0, 0.0, -0.075),
        selv_voltage_v=12.0,
        max_current_a=4.0,
        forearm_bypass_required=False,
        stl_rel_path="cad/stl/humanoid/gripper_module_obqr54.stl",
        description="Hot-swappable default parallel gripper with tactile finger contacts (CAN ID 0x21).",
    ),
    "kitchen_utensil": ExtensionModuleSpec(
        module_id="kitchen_utensil",
        tool_can_id=0x22,
        category="kitchen",
        name="Food-Safe 304SS Utensil Collet Coupler (Spatula/Ladle/Whisk)",
        mass_kg=0.24,
        tcp_offset_m=(0.0, 0.0, -0.195),
        selv_voltage_v=12.0,
        max_current_a=3.5,
        forearm_bypass_required=False,
        stl_rel_path="cad/stl/extensions/ext_kitchen_utensil_coupler.stl",
        description="PA12-CF collet locking commercial Ø10-12mm stainless kitchen utensils (no food contact on polymer).",
    ),
    "kitchen_pan_hook": ExtensionModuleSpec(
        module_id="kitchen_pan_hook",
        tool_can_id=0x23,
        category="kitchen",
        name="Anti-Twist Pan & Pot Handle Stabilizer Saddle",
        mass_kg=0.21,
        tcp_offset_m=(0.025, 0.0, -0.110),
        selv_voltage_v=12.0,
        max_current_a=0.5,
        forearm_bypass_required=False,
        stl_rel_path="cad/stl/extensions/ext_kitchen_pan_hook.stl",
        description="High-leverage twin-lug hook for holding or transferring skillet and saucepan handles.",
    ),
    "rotary_scrubber": ExtensionModuleSpec(
        module_id="rotary_scrubber",
        tool_can_id=0x24,
        category="cleaning",
        name="12V 35W Active Rotary Brush + Dorsal Silicone Squeegee",
        mass_kg=0.48,
        tcp_offset_m=(0.0, 0.0, -0.125),
        selv_voltage_v=12.0,
        max_current_a=5.0,
        forearm_bypass_required=True,
        stl_rel_path="cad/stl/extensions/ext_cleaning_rotary_scrubber.stl",
        description="Dual-mode motorized scrub pad (220 RPM) + 160mm squeegee blade + forearm spray tank collar.",
    ),
    "utility_caddy": ExtensionModuleSpec(
        module_id="utility_caddy",
        tool_can_id=0x25,
        category="utility",
        name="Forearm-Bypass Household Utility Caddy & Basket Hook (1.5 kg)",
        mass_kg=0.34,
        tcp_offset_m=(0.0, 0.0, -0.135),
        selv_voltage_v=12.0,
        max_current_a=0.5,
        forearm_bypass_required=True,
        stl_rel_path="cad/stl/extensions/ext_utility_caddy_basket.stl",
        description="Carries groceries, cups or small bottles anchored to the Ø50mm forearm collar to protect wrist_pitch.",
    ),
}


def get_extension_spec(module_id: str) -> ExtensionModuleSpec:
    if module_id not in EXTENSION_MODULES:
        raise KeyError(f"Unknown extension module '{module_id}'. Available: {sorted(EXTENSION_MODULES)}")
    return EXTENSION_MODULES[module_id]


def list_extension_specs() -> list[dict[str, Any]]:
    return [asdict(v) for v in EXTENSION_MODULES.values()]
