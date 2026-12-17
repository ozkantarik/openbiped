"""Local-first Edge LLM / VLM agent adapter routing offline/Ollama/Gemma calls to OpenBiped MCP."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from cognitive.mcp_server import OpenBipedMCPServer


@dataclass
class LocalLLMConfig:
    """Configuration for an OpenAI-compatible local inference endpoint (Ollama/llama.cpp/vLLM)."""

    endpoint: str | None = None  # e.g. "http://127.0.0.1:11434/v1/chat/completions"
    model: str = "gemma4:e2b"
    timeout_s: float = 10.0


class LocalLLMAdapter:
    """Translate user commands into bounded OpenBiped MCP tool calls without cloud API dependencies."""

    def __init__(
        self,
        mcp_server: OpenBipedMCPServer | None = None,
        cfg: LocalLLMConfig | None = None,
    ) -> None:
        self.mcp = mcp_server or OpenBipedMCPServer()
        self.cfg = cfg or LocalLLMConfig()

    def _rule_parse(self, prompt: str) -> tuple[str, dict[str, Any]]:
        txt = prompt.strip().lower()
        if any(k in txt for k in ("estop", "emergency", "halt", "acil")):
            return "emergency_stop", {"reason": "edge_llm_user_estop"}
        if "state" in txt or "status" in txt or "durum" in txt:
            return "get_state", {}
        if "perceive" in txt or "look" in txt or "see" in txt or "camera" in txt or "bak" in txt:
            return "perceive_scene", {}
        if "wash" in txt or "laundry" in txt or "çamaşır" in txt or "camasir" in txt:
            return "run_household_chore", {"chore": "wash_and_hang_laundry"}
        if "iron" in txt or "ütü" in txt or "utu" in txt:
            return "run_household_chore", {"chore": "iron_garment"}
        if "fold" in txt or "wardrobe" in txt or "katla" in txt or "dolap" in txt:
            return "run_household_chore", {"chore": "fold_and_store_wardrobe"}
        if "tidy" in txt or "kitchen" in txt or "clean" in txt or "topla" in txt:
            return "run_household_chore", {"chore": "tidy_kitchen"}
        if "fetch" in txt or "bring" in txt or "getir" in txt:
            m = re.search(r"(?:fetch|bring|getir)\s+([a-zA-Z0-9_\u00c0-\u024f]+)", txt)
            item = m.group(1) if m else "gömlek"
            return "run_household_chore", {"chore": "fetch_remembered_item", "item": item}
        if "squat" in txt or "walk" in txt or "yürü" in txt or "yuru" in txt:
            pz_m = re.search(r"(?:z|height)\s*=?\s*(0\.\d+)", txt)
            pz = float(pz_m.group(1)) if pz_m else (0.64 if "squat" in txt else None)
            args: dict[str, Any] = {"vx": 0.12, "duration_s": 0.8}
            if pz is not None:
                args["pelvis_z_m"] = pz
            return "walk_velocity", args
        return "stand", {"duration_s": 0.4}

    def _query_local_endpoint(self, prompt: str) -> tuple[str, dict[str, Any]] | None:
        if not self.cfg.endpoint:
            return None
        list_resp = self.mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) or {}
        tools = list_resp.get("result", {}).get("tools", [])
        tool_defs = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in tools[:10]
        ]
        body = json.dumps(
            {
                "model": self.cfg.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You control an OpenBiped domestic humanoid via safe tool calls. Pick one tool.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "tools": tool_defs,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError):
            return None

        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        tcalls = msg.get("tool_calls") or []
        if tcalls:
            fn = tcalls[0].get("function") or {}
            name = str(fn.get("name", "stand"))
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                if not isinstance(args, dict):
                    return None
            except (ValueError, TypeError):
                return None
            return name, args
        content = msg.get("content") or ""
        if content:
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "tool" in parsed:
                    return str(parsed["tool"]), dict(parsed.get("arguments") or {})
            except ValueError:
                pass
        return None

    def dispatch(self, prompt: str) -> dict[str, Any]:
        """Resolve prompt via local OpenAI-compatible LLM (or deterministic fallback) and run MCP tool."""
        parsed = self._query_local_endpoint(prompt)
        source = "local_llm_endpoint"
        if parsed is None:
            parsed = self._rule_parse(prompt)
            source = "deterministic_offline_parser"
        tool_name, args = parsed
        rpc_resp = self.mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": args},
            }
        )
        content = (rpc_resp or {}).get("result", {}).get("content", [])
        structured = json.loads(content[0]["text"]) if content else {}
        return {
            "source": source,
            "tool": tool_name,
            "arguments": args,
            "result": structured,
        }
