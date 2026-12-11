"""Verification tests for @register_chore plugin SDK, LinuxSocketCANHAL, and openbiped CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from cognitive.chore_registry import GLOBAL_CHORE_REGISTRY, register_chore
from cognitive.mcp_server import OpenBipedMCPServer
from control.household_tasks import ChoreResult, HouseholdChoreExecutor
from description.generator import REPO_ROOT
from hal.interface import ActuatorCommand
from hal.socketcan_hal import LinuxSocketCANHAL


def test_register_chore_sdk_and_mcp_discovery() -> None:
    @register_chore("sdk_smoke_chore", "Test SDK chore discovery in MCP tools/list")
    def _smoke(ex: HouseholdChoreExecutor, plot_path=None, reset_scene: bool = True) -> ChoreResult:
        _ = ex, plot_path, reset_scene
        return ChoreResult(
            chore_name="sdk_smoke_chore",
            success=True,
            duration_s=0.1,
            min_pelvis_z_m=0.74,
            max_tilt_deg=0.5,
            metrics={"custom_score": 1.0},
        )

    assert "sdk_smoke_chore" in GLOBAL_CHORE_REGISTRY.names()
    srv = OpenBipedMCPServer()
    tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools = {t["name"]: t for t in tools_resp["result"]["tools"]}
    assert "sdk_smoke_chore" in tools["run_household_chore"]["inputSchema"]["properties"]["chore"]["enum"]

    call_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "run_household_chore", "arguments": {"chore": "sdk_smoke_chore"}},
        }
    )
    assert not call_resp["result"]["isError"]
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["ok"] is True
    assert payload["metrics"]["custom_score"] == 1.0

    # Clean up test entry from global registry
    GLOBAL_CHORE_REGISTRY._chores.pop("sdk_smoke_chore", None)


def test_linux_socketcan_hal_dry_run_and_safety() -> None:
    hal = LinuxSocketCANHAL(dry_run=True)
    try:
        st0 = hal.read_sensors()
        assert st0.q.shape == (hal.nu,)
        assert not st0.estopped

        # Excessive position/torque must be clamped by SafetySupervisor before SocketCAN encode
        cmd = ActuatorCommand(
            q_des=np.full(hal.nu, 9.0),
            dq_des=np.zeros(hal.nu),
            kp=np.full(hal.nu, 80.0),
            kd=np.full(hal.nu, 4.0),
            t_ff=np.full(hal.nu, 500.0),
        )
        hal.write_commands(cmd)
        assert hal.transport.tx_count == hal.nu
        st1 = hal.read_sensors()
        assert np.all(np.isfinite(st1.q))

        hal.estop("test_can_estop")
        assert hal.read_sensors().estopped
        hal.reset_estop()
        assert not hal.read_sensors().estopped
    finally:
        hal.close()


def test_openbiped_cli_doctor_and_chore_list() -> None:
    res_doc = subprocess.run(
        [sys.executable, "-m", "openbiped.cli", "doctor"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Status: READY" in res_doc.stdout

    res_list = subprocess.run(
        [sys.executable, "-m", "openbiped.cli", "chore", "list"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(res_list.stdout)
    names = {c["name"] for c in items}
    assert {"pick_and_place_cup", "wipe_table_surface", "open_drawer", "tidy_kitchen"} <= names
