"""Standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 stdio server with unified HAL world."""

from __future__ import annotations

import json
import sys
from typing import Any

from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY
from cognitive.household_planner import HouseholdPlanner
from cognitive.skills import CognitiveSkillExecutor
from control.household_tasks import HouseholdChoreExecutor
from hal.interface import MuJoCoHAL
from sim.household_env import HouseholdSimEnv


def build_tools_schema() -> list[dict[str, Any]]:
    import control.extension_chores  # noqa: F401
    import control.household_tasks  # noqa: F401
    import control.laundry_wardrobe_tasks  # noqa: F401

    chore_names = GLOBAL_CHORE_REGISTRY.names() + ["tidy_kitchen", "tidy_and_memorize"]
    return [
        {
            "name": "get_state",
            "description": "Read current humanoid telemetry (pelvis height, RPY tilt, foot contact forces, motor temperatures, E-stop status).",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "perceive_scene",
            "description": "Aim active 2-DoF neck camera at kitchen counter, capture CPU depth rays (mj_multiRay), and return 3D objects in world & pelvis frames without oracle ground-truth.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "gaze_pitch": {"type": "number", "default": 0.56},
                    "gaze_yaw": {"type": "number", "default": 0.0},
                },
            },
        },
        {
            "name": "stand",
            "description": "Hold active closed-loop bipedal standing balance for duration_s seconds.",
            "inputSchema": {
                "type": "object",
                "properties": {"duration_s": {"type": "number", "default": 0.5, "minimum": 0.1, "maximum": 5.0}},
            },
        },
        {
            "name": "walk_velocity",
            "description": "Execute closed-loop Capture-Point (DCM) bipedal walking at commanded (vx, vy, wz).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "vx": {"type": "number", "default": 0.12},
                    "vy": {"type": "number", "default": 0.0},
                    "wz": {"type": "number", "default": 0.0},
                    "duration_s": {"type": "number", "default": 1.5},
                    "pelvis_z_m": {"type": "number", "minimum": 0.58, "maximum": 0.75},
                },
            },
        },
        {
            "name": "point_hand",
            "description": "Reach a 3D target [x, y, z] in pelvis frame with left or right hand while maintaining standing balance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "side": {"type": "string", "enum": ["left", "right"], "default": "right"},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "duration_s": {"type": "number", "default": 0.6},
                },
            },
        },
        {
            "name": "crouch",
            "description": "Lower pelvis height smoothly by depth_m meters while maintaining balance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "depth_m": {"type": "number", "default": 0.08},
                    "duration_s": {"type": "number", "default": 0.6},
                },
            },
        },
        {
            "name": "emergency_stop",
            "description": "Immediately latch hardware/simulation E-stop and transition actuators to safe damping.",
            "inputSchema": {
                "type": "object",
                "properties": {"reason": {"type": "string", "default": "mcp_emergency_stop"}},
            },
        },
        {
            "name": "run_household_chore",
            "description": "Execute a closed-loop domestic household chore in the unified MuJoCo scene through SafetySupervisor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "chore": {"type": "string", "enum": chore_names},
                    "reset_scene": {"type": "boolean", "default": True},
                    "item": {
                        "type": "string",
                        "description": "Optional remembered object/clothing query for fetch_remembered_item (e.g. 'gömlek', 'shirt', 'utility_item', 'eşya').",
                    },
                },
                "required": ["chore"],
            },
        },
        {
            "name": "query_spatial_memory",
            "description": "Inspect OpenBiped's persistent spatial memory (where clothes & household items were placed, door joints, coordinates).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Optional item name or alias (omit to list all entries)."},
                },
            },
        },
    ]


TOOLS_SCHEMA: list[dict[str, Any]] = build_tools_schema()


class OpenBipedMCPServer:
    """JSON-RPC 2.0 stdio server unifying skills, ego-perception, and household chores in ONE MuJoCoHAL."""

    def __init__(self, executor: CognitiveSkillExecutor | None = None) -> None:
        if executor is not None:
            self.executor = executor
            self.household = HouseholdPlanner(
                HouseholdChoreExecutor(hal=executor.hal if isinstance(executor.hal, MuJoCoHAL) else None)
            )
        else:
            # Shared single household world + single SafetySupervisor-guarded HAL (zero split-brain!)
            env = HouseholdSimEnv()
            shared_hal = MuJoCoHAL(engine=env.engine)
            self.executor = CognitiveSkillExecutor(hal=shared_hal)
            self.chore_executor = HouseholdChoreExecutor(env=env, hal=shared_hal)
            self.household = HouseholdPlanner(self.chore_executor)

    def _perceive_scene(self, gaze_pitch: float = 0.56, gaze_yaw: float = 0.0) -> dict[str, Any]:
        if self.executor.hal.read_sensors().estopped:
            return {"ok": False, "error": "Rejected: robot is E-stopped", "state": self.executor.get_state()}
        snap, objs = self.household.executor.perceive_scene(gaze_pitch=gaze_pitch, gaze_yaw=gaze_yaw)
        return {
            "ok": True,
            "timestamp_s": round(snap.time_s, 4),
            "objects": self.household.executor.perception.summarize(objs.values()),
            "state": self.executor.get_state(),
        }

    def _query_spatial_memory(self, query: str | None = None) -> dict[str, Any]:
        mem = self.household.spatial_memory
        if query:
            rec = mem.recall(query)
            return {
                "ok": True,
                "query": query,
                "found": rec is not None,
                "record": None
                if rec is None
                else {
                    "item_name": rec.item_name,
                    "category": rec.category,
                    "location_id": rec.location_id,
                    "world_pos": rec.world_pos,
                    "door_joint": rec.door_joint,
                    "notes": rec.notes,
                },
            }
        return {"ok": True, "records": mem.summary()}

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "openbiped-mcp", "version": "0.3.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": build_tools_schema()}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            dispatch = {
                "get_state": lambda a: self.executor.get_state(),
                "perceive_scene": lambda a: self._perceive_scene(**a),
                "stand": lambda a: self.executor.stand(**a),
                "walk_velocity": lambda a: self.executor.walk_velocity(**a),
                "point_hand": lambda a: self.executor.point_hand(**a),
                "crouch": lambda a: self.executor.crouch(**a),
                "emergency_stop": lambda a: self.executor.emergency_stop(**a),
                "run_household_chore": lambda a: (
                    {"ok": False, "error": "Rejected: robot is E-stopped"}
                    if self.executor.hal.read_sensors().estopped
                    else self.household.run_chore(**a)
                ),
                "query_spatial_memory": lambda a: self._query_spatial_memory(**a),
            }
            if name not in dispatch:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            try:
                res = dispatch[name](args)
            except (TypeError, ValueError) as exc:
                res = {"ok": False, "error": f"Invalid tool arguments: {exc}"}
            is_err = not bool(res.get("ok", True))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res)}],
                    "isError": is_err,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
            except Exception as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": str(exc)},
                }
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    OpenBipedMCPServer().serve_stdio()
