"""Layer-2 Async Cloud AI Gateway for OpenBiped Onboard Torso Mini-PC (Safety-Isolated)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from cognitive.mcp_server import OpenBipedMCPServer

ALLOWED_CLOUD_TOOLS = frozenset(
    {
        "get_state",
        "perceive_scene",
        "query_spatial_memory",
        "stand",
        "walk_velocity",
        "point_hand",
        "crouch",
        "run_household_chore",
        "emergency_stop",
    }
)


@dataclass
class MiniPCNodeConfig:
    """Onboard torso Mini-PC hardware/network profile (115x115x45mm NUC/Jetson carrier)."""

    node_id: str = "openbiped-torso-minipc-01"
    cloud_endpoint: str = "wss://api.openbiped.cloud/v1/robot-uplink"
    bind_host: str = "127.0.0.1"
    bind_port: int = 8770
    token_env_var: str = "OPENBIPED_CLOUD_TOKEN"
    hmac_secret_env_var: str = "OPENBIPED_CLOUD_HMAC_KEY"
    allow_insecure_dev: bool = False
    max_clock_skew_s: float = 5.0
    max_command_lease_ttl_s: float = 1.5
    can_buses: tuple[str, ...] = ("can0", "can1", "can2", "can3")
    max_uplink_hz: float = 5.0


@dataclass
class CloudLeaseState:
    """Dead-man lease tracking last authenticated cloud command."""

    last_cmd_monotonic_s: float = 0.0
    lease_ttl_s: float = 1.0
    last_command_name: str = "stand"
    expired_safe_holds: int = 0
    history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=256))

    def is_expired(self, now_s: float) -> bool:
        if self.last_cmd_monotonic_s <= 0.0:
            return False
        return (now_s - self.last_cmd_monotonic_s) > self.lease_ttl_s


class CloudAIGateway:
    """Asynchronous Cloud LLM/VLM gateway isolating remote AI from local 500/50Hz SafetySupervisor."""

    def __init__(
        self,
        mcp_server: OpenBipedMCPServer | None = None,
        config: MiniPCNodeConfig | None = None,
    ) -> None:
        self.config = config or MiniPCNodeConfig()
        self.mcp = mcp_server or OpenBipedMCPServer()
        self.lease = CloudLeaseState(lease_ttl_s=self.config.max_command_lease_ttl_s)
        self._exec_lock: asyncio.Lock | None = None
        self._seen_digests: dict[str, float] = {}

    def sign_payload(self, payload_bytes: bytes, secret: str | None = None, timestamp_header: str = "") -> str:
        key = (secret if secret is not None else os.environ.get(self.config.hmac_secret_env_var, "")).encode("utf-8")
        if not key:
            return ""
        msg = (f"{timestamp_header}.".encode() + payload_bytes) if timestamp_header else payload_bytes
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def verify_signature(
        self,
        payload_bytes: bytes,
        signature: str,
        secret: str | None = None,
        timestamp_header: str = "",
        auth_header: str = "",
        now_unix_s: float | None = None,
    ) -> bool:
        token = os.environ.get(self.config.token_env_var, "")
        if token and not hmac.compare_digest(auth_header, f"Bearer {token}"):
            return False
        key_str = secret if secret is not None else os.environ.get(self.config.hmac_secret_env_var, "")
        key = key_str.encode("utf-8")
        if not key:
            # Fail-closed by default; opt-in local dev loopback only
            return bool(self.config.allow_insecure_dev and self.config.bind_host == "127.0.0.1" and not token)
        if not signature:
            return False
        if timestamp_header:
            try:
                ts = float(timestamp_header)
            except ValueError:
                return False
            if not math.isfinite(ts):
                return False
            cur = time.time() if now_unix_s is None else now_unix_s
            if abs(cur - ts) > self.config.max_clock_skew_s:
                return False
            msg = f"{timestamp_header}.".encode() + payload_bytes
        else:
            msg = payload_bytes
        expected = hmac.new(key, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, signature):
            return False
        if timestamp_header:
            cur = time.time() if now_unix_s is None else now_unix_s
            cutoff = cur - self.config.max_clock_skew_s - 1.0
            for k in [dk for dk, exp in self._seen_digests.items() if exp < cutoff]:
                self._seen_digests.pop(k, None)
            digest_key = hashlib.sha256(msg + b"|" + signature.encode("ascii", errors="ignore")).hexdigest()
            if digest_key in self._seen_digests:
                return False
            self._seen_digests[digest_key] = float(timestamp_header)
            if len(self._seen_digests) > 2048:
                oldest = sorted(self._seen_digests.items(), key=lambda kv: kv[1])[:512]
                for ok_k, _ in oldest:
                    self._seen_digests.pop(ok_k, None)
        return True

    def verify_telemetry_auth(self, auth_header: str = "") -> bool:
        token = os.environ.get(self.config.token_env_var, "")
        if token:
            return hmac.compare_digest(auth_header, f"Bearer {token}")
        return bool(self.config.allow_insecure_dev or self.config.bind_host == "127.0.0.1")

    def build_uplink_telemetry(self) -> dict[str, Any]:
        """Compact state + SpatialMemory summary pushed asynchronously to Cloud AI at <=5 Hz."""
        state = self.mcp.executor.get_state()
        mem = self.mcp.household.spatial_memory.summary()
        return {
            "node_id": self.config.node_id,
            "timestamp_s": time.time(),
            "layer0_rt_hz": 500,
            "layer1_local_hz": 50,
            "can_buses": list(self.config.can_buses),
            "robot_state": state,
            "spatial_memory": mem,
            "lease": {
                "last_command": self.lease.last_command_name,
                "ttl_s": self.lease.lease_ttl_s,
                "expired_safe_holds": self.lease.expired_safe_holds,
            },
        }

    def check_lease_watchdog(self, now_s: float | None = None) -> bool:
        """Fallback to active bipedal stand if cloud lease TTL expires mid-task."""
        t = time.monotonic() if now_s is None else now_s
        if self.lease.is_expired(t):
            self.mcp.executor.stand(duration_s=0.2)
            self.lease.last_cmd_monotonic_s = 0.0
            self.lease.last_command_name = "stand(watchdog_lease_expired)"
            self.lease.expired_safe_holds += 1
            return True
        return False

    def handle_cloud_command(
        self,
        envelope: dict[str, Any],
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Validate lease TTL + semantic allowlist and route safely through OpenBipedMCPServer."""
        if not isinstance(envelope, dict):
            return {"ok": False, "rejected": True, "reason": "Envelope must be a JSON object"}
        raw_args = envelope.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return {"ok": False, "rejected": True, "reason": "Command 'arguments' must be a JSON object"}
        tool = str(envelope.get("tool", ""))
        args = dict(raw_args or {})
        try:
            cmd_id = int(envelope.get("id", 1))
        except (TypeError, ValueError):
            cmd_id = 1
        try:
            ttl = float(envelope.get("lease_ttl_s", self.config.max_command_lease_ttl_s))
        except (TypeError, ValueError):
            return {"ok": False, "rejected": True, "reason": "Malformed lease_ttl_s"}

        if tool not in ALLOWED_CLOUD_TOOLS:
            return {
                "ok": False,
                "rejected": True,
                "reason": f"Security boundary: cloud cannot invoke '{tool}'. Only semantic MCP tools allowed.",
            }
        if not math.isfinite(ttl) or ttl <= 0.0 or ttl > self.config.max_command_lease_ttl_s:
            return {
                "ok": False,
                "rejected": True,
                "reason": f"Lease TTL {ttl}s invalid or exceeds safety cap ({self.config.max_command_lease_ttl_s:.2f}s).",
            }
        if tool == "walk_velocity":
            raw_dur = args.get("duration_s", 1.5)
            try:
                dur = float(raw_dur)
            except (TypeError, ValueError):
                return {"ok": False, "rejected": True, "reason": "Malformed walk_velocity duration_s"}
            if not math.isfinite(dur) or dur <= 0.0 or dur > ttl:
                return {
                    "ok": False,
                    "rejected": True,
                    "reason": f"walk_velocity duration_s ({dur}s) must fit inside active lease TTL ({ttl:.2f}s).",
                }

        # Arm dead-man lease BEFORE dispatching long blocking chores so watchdog covers first & overrunning commands!
        t_start = time.monotonic() if now_s is None else now_s
        if tool != "emergency_stop":
            self.lease.last_cmd_monotonic_s = t_start
            self.lease.lease_ttl_s = ttl
            self.lease.last_command_name = tool

        resp = self.mcp.handle_request(
            {
                "jsonrpc": "2.0",
                "id": cmd_id,
                "method": "tools/call",
                "params": {"name": tool, "arguments": args},
            }
        )
        assert resp is not None
        if "error" in resp:
            self.lease.last_cmd_monotonic_s = 0.0
            return {"ok": False, "error": resp["error"]}

        payload = json.loads(resp["result"]["content"][0]["text"])
        ok = bool(payload.get("ok", True))
        if tool == "emergency_stop" or self.mcp.executor.hal.read_sensors().estopped or not ok:
            # Never overwrite an E-stop / aborted watchdog hold back to active lease!
            self.lease.last_cmd_monotonic_s = 0.0
        else:
            t_end = time.monotonic() if now_s is None else now_s
            self.lease.last_cmd_monotonic_s = t_end
            self.lease.lease_ttl_s = ttl
            self.lease.last_command_name = tool
        self.lease.history.append({"tool": tool, "ttl_s": ttl, "ok": ok})
        return {"ok": ok, "tool": tool, "lease_ttl_s": ttl, "result": payload}

    async def _watchdog_loop(self, period_s: float = 0.05) -> None:
        while True:
            await asyncio.sleep(period_s)
            if self._exec_lock is None:
                self._exec_lock = asyncio.Lock()
            t_now = time.monotonic()
            if not self.lease.is_expired(t_now):
                continue
            if self._exec_lock.locked():
                # Preempt an active long-running chore immediately without head-of-line lock blocking!
                self.mcp.executor.hal.estop("Cloud dead-man lease expired during active skill")
                self.lease.last_cmd_monotonic_s = 0.0
                self.lease.last_command_name = "estop(watchdog_lease_expired_preempt)"
                self.lease.expired_safe_holds += 1
            else:
                async with self._exec_lock:
                    await asyncio.to_thread(self.check_lease_watchdog, t_now)

    async def _handle_http_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._exec_lock is None:
            self._exec_lock = asyncio.Lock()
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=2.0)
            if not req_line:
                return
            parts = req_line.decode("utf-8", errors="ignore").split()
            method = parts[0] if len(parts) >= 1 else "GET"
            path = parts[1] if len(parts) >= 2 else "/"
            content_len = 0
            sig = ""
            ts_hdr = ""
            auth_hdr = ""
            hdr_count = 0
            while True:
                hdr = await asyncio.wait_for(reader.readline(), timeout=2.0)
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
                hdr_count += 1
                if hdr_count > 32:
                    content_len = -2
                    break
                text = hdr.decode("utf-8", errors="ignore").strip()
                low = text.lower()
                if low.startswith("content-length:"):
                    try:
                        content_len = int(text.split(":", 1)[1].strip())
                    except ValueError:
                        content_len = -1
                elif low.startswith("x-openbiped-signature:"):
                    sig = text.split(":", 1)[1].strip()
                elif low.startswith("x-openbiped-timestamp:"):
                    ts_hdr = text.split(":", 1)[1].strip()
                elif low.startswith("authorization:"):
                    auth_hdr = text.split(":", 1)[1].strip()

            if content_len == -2:
                out = {"ok": False, "error": "Too many HTTP headers"}
                status = "431 Request Header Fields Too Large"
            elif content_len < 0 or content_len > 65536:
                out = {"ok": False, "error": "Invalid or oversized Content-Length (max 65536 bytes)"}
                status = "413 Payload Too Large" if content_len > 65536 else "400 Bad Request"
            else:
                body = await asyncio.wait_for(reader.readexactly(content_len), timeout=2.0) if content_len > 0 else b"{}"
                if method == "GET" and path.startswith("/health"):
                    out = {"ok": True, "node": asdict(self.config)}
                    status = "200 OK"
                elif method == "GET" and path.startswith("/telemetry"):
                    if not self.verify_telemetry_auth(auth_header=auth_hdr):
                        out = {"ok": False, "reason": "Telemetry Bearer auth required"}
                        status = "401 Unauthorized"
                    else:
                        async with self._exec_lock:
                            out = await asyncio.to_thread(self.build_uplink_telemetry)
                        status = "200 OK"
                elif method == "POST" and path.startswith("/command"):
                    key_active = bool(os.environ.get(self.config.hmac_secret_env_var, ""))
                    if key_active and not ts_hdr:
                        out = {"ok": False, "reason": "Missing X-OpenBiped-Timestamp anti-replay header"}
                        status = "401 Unauthorized"
                    elif not self.verify_signature(body, sig, timestamp_header=ts_hdr, auth_header=auth_hdr):
                        out = {"ok": False, "reason": "HMAC/token/timestamp verification or replay check failed"}
                        status = "401 Unauthorized"
                    else:
                        try:
                            env_msg = json.loads(body.decode("utf-8"))
                        except Exception:
                            out = {"ok": False, "reason": "Invalid JSON body"}
                            status = "400 Bad Request"
                        else:
                            if isinstance(env_msg, dict) and env_msg.get("tool") == "emergency_stop":
                                if self._exec_lock.locked():
                                    # Thread-safe immediate latch preemption (no lockless MjData step race!)
                                    raw_es_args = env_msg.get("arguments")
                                    reason = str(raw_es_args.get("reason", "cloud_emergency_stop") if isinstance(raw_es_args, dict) else "cloud_emergency_stop")
                                    self.mcp.executor.hal.estop(reason)
                                    self.mcp.executor.arbiter.mode = self.mcp.executor.arbiter.mode.ESTOPPED
                                    self.lease.last_cmd_monotonic_s = 0.0
                                    self.lease.last_command_name = "emergency_stop(preempt)"
                                    out = {
                                        "ok": True,
                                        "tool": "emergency_stop",
                                        "result": {"ok": True, "action": "emergency_stop", "preempted": True, "state": {"estopped": True}},
                                    }
                                else:
                                    async with self._exec_lock:
                                        out = await asyncio.to_thread(self.handle_cloud_command, env_msg)
                            else:
                                async with self._exec_lock:
                                    out = await asyncio.to_thread(self.handle_cloud_command, env_msg)
                            status = "200 OK" if out.get("ok", False) else "400 Bad Request"
                else:
                    out = {"ok": False, "error": f"Unknown route {method} {path}"}
                    status = "404 Not Found"

            raw = json.dumps(out).encode("utf-8")
            resp_hdr = (
                f"HTTP/1.1 {status}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(raw)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(resp_hdr + raw)
            await writer.drain()
        except TimeoutError:
            pass
        finally:
            writer.close()

    async def serve_forever_async(self) -> None:
        server = await asyncio.start_server(self._handle_http_client, self.config.bind_host, self.config.bind_port)
        wd_task = asyncio.create_task(self._watchdog_loop())
        try:
            async with server:
                await server.serve_forever()
        finally:
            wd_task.cancel()
            await asyncio.gather(wd_task, return_exceptions=True)

    def serve_forever(self) -> None:
        asyncio.run(self.serve_forever_async())
