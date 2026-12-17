"""Verification tests for home 3D-printable STLs, OB-QR-54 extension modules & Layer-2 Mini-PC Cloud AI gateway."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from cad.extensions_cad import generate_extension_stl_parts
from cad.humanoid_cad import generate_humanoid_stl_parts
from cad.stl_mesh import audit_stl_file
from cognitive.cloud_bridge import CloudAIGateway, MiniPCNodeConfig
from cognitive.household_planner import HouseholdPlanner
from description.extension_registry import get_extension_spec, list_extension_specs
from description.generator import REPO_ROOT


def test_all_humanoid_and_extension_stls_watertight_and_fit_home_bed(tmp_path: Path) -> None:
    h_parts, h_plan_path = generate_humanoid_stl_parts(out_dir=tmp_path / "humanoid")
    e_parts, e_plan_path = generate_extension_stl_parts(out_dir=tmp_path / "extensions")

    assert len(h_parts) >= 16
    assert len(e_parts) == 5

    for p in h_parts + e_parts:
        raw_p = Path(p.stl_rel_path)
        stl_path = raw_p if raw_p.is_absolute() else ((REPO_ROOT / raw_p) if (REPO_ROOT / raw_p).exists() else (tmp_path / raw_p))
        audit = audit_stl_file(stl_path)
        assert audit.watertight, f"{p.part_id} is not watertight: {audit}"
        assert audit.connected_components == 1, f"{p.part_id} has multiple disconnected shells: {audit}"
        assert audit.nonmanifold_edges == 0
        assert audit.boundary_edges == 0
        assert audit.volume_cm3 > 0.0
        assert audit.fits_home_printer_220mm, f"{p.part_id} exceeds 220mm printer bed: {audit.bbox_size_mm}"
        assert audit.fits_safe_envelope_210mm, f"{p.part_id} exceeds safe 210mm envelope: {audit.bbox_size_mm}"

    # Verify generated plans in repo cad/ match
    assert h_plan_path.is_file() and e_plan_path.is_file()
    h_plan = json.loads(h_plan_path.read_text(encoding="utf-8"))
    assert h_plan["all_watertight"] is True
    assert h_plan["all_fit_210mm_home_bed"] is True


def test_extension_registry_and_physics_chores() -> None:
    specs = {s["module_id"]: s for s in list_extension_specs()}
    assert {"parallel_gripper", "kitchen_utensil", "kitchen_pan_hook", "rotary_scrubber", "utility_caddy"}.issubset(specs)
    assert get_extension_spec("rotary_scrubber").selv_voltage_v == 12.0
    assert get_extension_spec("rotary_scrubber").forearm_bypass_required is True

    hp = HouseholdPlanner()
    meal = hp.run_chore("prepare_meal_utensil")
    assert meal["ok"] is True, f"Meal utensil failed: {meal}"
    assert meal["metrics"]["utensil_stir_arc_m"] >= 0.18

    clean = hp.run_chore("scrub_and_squeegee_clean")
    assert clean["ok"] is True, f"Cleaning scrubber failed: {clean}"
    assert clean["metrics"]["clean_sweep_disp_m"] >= 0.04
    assert clean["metrics"]["zero_oracle_perceived"] == 1.0

    caddy = hp.run_chore("carry_utility_caddy")
    assert caddy["ok"] is True, f"Utility caddy carry failed: {caddy}"


def test_obqr54_mating_clearance_and_bom_mass() -> None:
    import math

    from cad.humanoid_cad import (
        OBQR54_DOVETAIL_DEPTH_MM,
        OBQR54_FDM_CLEARANCE_SIDE_MM,
        OBQR54_MALE_TIP_W_MM,
    )
    from description.generator import load_spec
    from hardware.sizing import build_bom, compute_power_and_thermal_budget

    dx = OBQR54_DOVETAIL_DEPTH_MM / math.tan(math.radians(60.0))
    female_mouth_w = OBQR54_MALE_TIP_W_MM - 2.0 * dx + 2.0 * OBQR54_FDM_CLEARANCE_SIDE_MM
    female_floor_w = OBQR54_MALE_TIP_W_MM + 2.0 * OBQR54_FDM_CLEARANCE_SIDE_MM
    male_neck_w = OBQR54_MALE_TIP_W_MM - 2.0 * dx
    assert female_mouth_w < female_floor_w, "OB-QR-54 female pocket must be a locking undercut!"
    assert (female_mouth_w - male_neck_w) * 0.5 >= 0.30, "Need >=0.30mm/side FDM mouth clearance"

    for spec_d in list_extension_specs():
        assert spec_d["selv_voltage_v"] == 12.0
        assert spec_d["max_current_a"] <= 6.0

    spec = load_spec()
    bom_mass = round(sum(float(r["quantity"]) * float(r["unit_mass_kg"]) for r in build_bom(spec)), 3)
    bud_mass = round(compute_power_and_thermal_budget(spec)["total_mass_kg"], 3)
    assert abs(bom_mass - bud_mass) <= 0.01, f"BOM {bom_mass} kg != spec {bud_mass} kg"


def test_cloud_ai_gateway_safety_boundaries_hmac_and_http(monkeypatch) -> None:
    cfg = MiniPCNodeConfig(bind_host="127.0.0.1", bind_port=0)
    gw = CloudAIGateway(config=cfg)

    # 0. Fail-closed by default when no HMAC key is configured (unless allow_insecure_dev=True)
    monkeypatch.delenv("OPENBIPED_CLOUD_HMAC_KEY", raising=False)
    monkeypatch.delenv("OPENBIPED_CLOUD_TOKEN", raising=False)
    assert gw.verify_signature(b"{}", "") is False
    gw_dev = CloudAIGateway(config=MiniPCNodeConfig(bind_host="127.0.0.1", bind_port=0, allow_insecure_dev=True))
    assert gw_dev.verify_signature(b"{}", "") is True

    # 1. Reject disallowed tools, malformed/NaN/excessive TTL leases, omitted walk duration & Layer-1 NaN
    bad_tool = gw.handle_cloud_command({"id": 1, "tool": "raw_joint_torque", "arguments": {}, "lease_ttl_s": 0.5})
    assert bad_tool["ok"] is False and bad_tool["rejected"] is True

    bad_ttl = gw.handle_cloud_command({"id": 2, "tool": "stand", "arguments": {}, "lease_ttl_s": 9.9})
    assert bad_ttl["ok"] is False and bad_ttl["rejected"] is True

    nan_ttl = gw.handle_cloud_command({"id": 21, "tool": "stand", "arguments": {}, "lease_ttl_s": float("nan")})
    assert nan_ttl["ok"] is False and nan_ttl["rejected"] is True

    long_walk = gw.handle_cloud_command({"id": 22, "tool": "walk_velocity", "arguments": {"vx": 0.1, "duration_s": 2.0}, "lease_ttl_s": 0.5})
    assert long_walk["ok"] is False and long_walk["rejected"] is True

    omitted_dur_walk = gw.handle_cloud_command({"id": 23, "tool": "walk_velocity", "arguments": {"vx": 0.1}, "lease_ttl_s": 0.5})
    assert omitted_dur_walk["ok"] is False and omitted_dur_walk["rejected"] is True

    nan_vx = gw.handle_cloud_command({"id": 24, "tool": "walk_velocity", "arguments": {"vx": float("nan"), "duration_s": 0.2}, "lease_ttl_s": 0.5})
    assert nan_vx["ok"] is False and gw.mcp.executor.hal.read_sensors().estopped is False

    # 2. Valid bounded command passes & expires cleanly into safe stand on timeout
    ok_cmd = gw.handle_cloud_command({"id": 3, "tool": "stand", "arguments": {"duration_s": 0.2}, "lease_ttl_s": 0.5}, now_s=100.0)
    assert ok_cmd["ok"] is True
    assert gw.check_lease_watchdog(now_s=100.3) is False
    assert gw.check_lease_watchdog(now_s=101.2) is True
    assert gw.lease.expired_safe_holds == 1

    # 3. HMAC + ±5s replay cache + Bearer token verification
    raw_body = json.dumps({"id": 4, "tool": "get_state", "arguments": {}, "lease_ttl_s": 0.5}).encode("utf-8")
    now_u = time.time()
    ts_str = f"{now_u:.3f}"
    sig = gw.sign_payload(raw_body, secret="test-hmac-secret", timestamp_header=ts_str)
    assert gw.verify_signature(raw_body, sig, secret="test-hmac-secret", timestamp_header=ts_str, now_unix_s=now_u) is True
    assert gw.verify_signature(raw_body, sig, secret="test-hmac-secret", timestamp_header=ts_str, now_unix_s=now_u) is False  # replay blocked!
    assert gw.verify_signature(raw_body, "deadbeef", secret="test-hmac-secret", timestamp_header=ts_str, now_unix_s=now_u) is False
    assert gw.verify_signature(raw_body, sig, secret="test-hmac-secret", timestamp_header="1000.0", now_unix_s=now_u) is False

    monkeypatch.setenv("OPENBIPED_CLOUD_HMAC_KEY", "test-hmac-secret")
    monkeypatch.setenv("OPENBIPED_CLOUD_TOKEN", "bearer-secret")
    ts_str2 = f"{now_u + 0.01:.3f}"
    sig2 = gw.sign_payload(raw_body, timestamp_header=ts_str2)
    assert gw.verify_signature(raw_body, sig2, timestamp_header=ts_str2, auth_header="Bearer wrong", now_unix_s=now_u) is False
    assert gw.verify_signature(raw_body, sig2, timestamp_header=ts_str2, auth_header="Bearer bearer-secret", now_unix_s=now_u) is True

    # 4. Live HTTP auth-gated /telemetry + signed /command + emergency_stop preemption
    import asyncio

    port_holder: dict[str, int] = {}

    async def _run_srv() -> None:
        srv = await asyncio.start_server(gw._handle_http_client, "127.0.0.1", 0)
        port_holder["port"] = srv.sockets[0].getsockname()[1]
        async with srv:
            await asyncio.sleep(2.5)

    t = threading.Thread(target=lambda: asyncio.run(_run_srv()), daemon=True)
    t.start()
    for _ in range(40):
        if "port" in port_holder:
            break
        time.sleep(0.05)

    port = port_holder["port"]
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/telemetry", timeout=3.0)
        raise AssertionError("Unauthenticated /telemetry must be rejected when token is configured")
    except urllib.error.HTTPError as exc:
        assert exc.code == 401

    tel_req = urllib.request.Request(f"http://127.0.0.1:{port}/telemetry", headers={"Authorization": "Bearer bearer-secret"})
    with urllib.request.urlopen(tel_req, timeout=3.0) as resp:
        tel = json.loads(resp.read().decode("utf-8"))
        assert tel["node_id"] == cfg.node_id
        assert tel["layer0_rt_hz"] == 500
        assert "spatial_memory" in tel

    ts_live = f"{time.time():.3f}"
    sig_live = gw.sign_payload(raw_body, timestamp_header=ts_live)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/command",
        data=raw_body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer bearer-secret",
            "X-OpenBiped-Timestamp": ts_live,
            "X-OpenBiped-Signature": sig_live,
        },
    )
    with urllib.request.urlopen(req, timeout=3.0) as resp:
        cmd_res = json.loads(resp.read().decode("utf-8"))
        assert cmd_res["ok"] is True and cmd_res["tool"] == "get_state"

    estop_body = json.dumps({"id": 5, "tool": "emergency_stop", "arguments": {"reason": "test_preempt"}, "lease_ttl_s": 0.5}).encode("utf-8")
    ts_es = f"{time.time():.3f}"
    req_es = urllib.request.Request(
        f"http://127.0.0.1:{port}/command",
        data=estop_body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer bearer-secret",
            "X-OpenBiped-Timestamp": ts_es,
            "X-OpenBiped-Signature": gw.sign_payload(estop_body, timestamp_header=ts_es),
        },
    )
    with urllib.request.urlopen(req_es, timeout=3.0) as resp:
        es_res = json.loads(resp.read().decode("utf-8"))
        assert es_res["ok"] is True and es_res["result"]["state"]["estopped"] is True
