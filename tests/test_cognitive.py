"""Gate 6 integration tests for MCP JSON-RPC stdio server, skills, and safety arbiter."""

import json
import subprocess
import sys

from description.generator import REPO_ROOT


def _send_rpc(proc: subprocess.Popen[str], req: dict) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    return json.loads(line)


def test_mcp_stdio_closed_loop_and_safety_rejection() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "cognitive.mcp_server"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        init_resp = _send_rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "openbiped-mcp"

        tools_resp = _send_rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {"get_state", "stand", "walk_velocity", "point_hand", "crouch", "emergency_stop"} <= names

        # 1. Read live state
        st_resp = _send_rpc(
            proc,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_state", "arguments": {}}},
        )
        assert not st_resp["result"]["isError"]
        st_data = json.loads(st_resp["result"]["content"][0]["text"])
        assert st_data["pelvis_z_m"] > 0.70

        # 2. Point hand in closed-loop MuJoCo
        pt_resp = _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "point_hand",
                    "arguments": {"side": "right", "target_xyz": [0.28, -0.18, 0.22], "duration_s": 0.4},
                },
            },
        )
        assert not pt_resp["result"]["isError"]
        pt_data = json.loads(pt_resp["result"]["content"][0]["text"])
        assert pt_data["ik_error_m"] < 1e-3
        assert pt_data["state"]["pelvis_z_m"] > 0.65

        # 3. Walk velocity in closed-loop MuJoCo
        wk_resp = _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "walk_velocity", "arguments": {"vx": 0.12, "duration_s": 1.2}},
            },
        )
        assert not wk_resp["result"]["isError"]
        wk_data = json.loads(wk_resp["result"]["content"][0]["text"])
        assert wk_data["state"]["pelvis_z_m"] > 0.65

        # 4. Reject unsafe out-of-bounds velocity
        bad_resp = _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "walk_velocity", "arguments": {"vx": 5.0, "duration_s": 1.0}},
            },
        )
        assert bad_resp["result"]["isError"]

        # 5. Trigger emergency stop and verify subsequent walk is rejected
        es_resp = _send_rpc(
            proc,
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "emergency_stop", "arguments": {}}},
        )
        assert not es_resp["result"]["isError"]
        after_es = _send_rpc(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "walk_velocity", "arguments": {"vx": 0.10, "duration_s": 0.5}},
            },
        )
        assert after_es["result"]["isError"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)
