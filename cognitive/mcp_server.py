"""Standards-compliant Model Context Protocol (MCP) JSON-RPC 2.0 stdio server."""

from __future__ import annotations

import json
import sys
from typing import Any

from cognitive.household_planner import HouseholdPlanner
from cognitive.skills import CognitiveSkillExecutor

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "get_state",
        "description": "Read current humanoid telemetry (pelvis height, RPY tilt, foot contact forces, motor temperatures, E-stop status).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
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
        "description": "Execute closed-loop LIPM bipedal walking at commanded (vx, vy, wz).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vx": {"type": "number", "default": 0.12},
                "vy": {"type": "number", "default": 0.0},
                "wz": {"type": "number", "default": 0.0},
                "duration_s": {"type": "number", "default": 1.5},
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
        "description": "Execute a closed-loop Series 2 domestic household chore in the MuJoCo kitchen/living scene.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chore": {
                    "type": "string",
                    "enum": [
                        "pick_and_place_cup",
                        "wipe_table_surface",
                        "open_drawer",
                        "close_drawer",
                        "bimanual_carry_laundry",
                        "tidy_kitchen",
                    ],
                }
            },
            "required": ["chore"],
        },
    },
]


class OpenBipedMCPServer:
    """JSON-RPC 2.0 stdio server exposing OpenBiped cognitive skills and household chores."""

    def __init__(self, executor: CognitiveSkillExecutor | None = None) -> None:
        self.executor = executor or CognitiveSkillExecutor()
        self.household = HouseholdPlanner()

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
                    "serverInfo": {"name": "openbiped-mcp", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SCHEMA}}

        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            dispatch = {
                "get_state": lambda a: self.executor.get_state(),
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
            }
            if name not in dispatch:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
            res = dispatch[name](args)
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
