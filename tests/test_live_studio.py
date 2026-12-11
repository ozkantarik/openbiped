"""Headless verification tests for GPU-free LiveStudio HTTP+WebGL server & replay export."""

from __future__ import annotations

import asyncio
import json
import urllib.request
from pathlib import Path

from viz.live_studio import LiveStudioServer, export_replay_json


def test_live_studio_headless_http_and_frame_budget(tmp_path: Path) -> None:
    async def _run() -> None:
        srv = LiveStudioServer(host="127.0.0.1", port=0)
        tcp_srv = await srv.start_async()
        port = srv.port
        try:
            def _fetch() -> tuple[dict, dict, dict]:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/schema", timeout=5) as r:
                    schema = json.loads(r.read().decode("utf-8"))
                # Step physics 20 ticks over 2 frame fetches + push action
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/action/push",
                    data=json.dumps({"fy": 15.0}).encode("utf-8"),
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    act = json.loads(r.read().decode("utf-8"))
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/frame", timeout=5) as r:
                    frame = json.loads(r.read().decode("utf-8"))
                return schema, act, frame

            schema, act, frame = await asyncio.to_thread(_fetch)
            assert schema["nu"] == 32
            assert schema["ngeom"] >= 30
            assert act["ok"] is True
            assert len(frame["geom_pos"]) == schema["ngeom"]
            assert len(frame["geom_xmat"]) == schema["ngeom"]
            assert frame["depth"] is not None
            assert frame["depth"]["w"] == 48 and frame["depth"]["h"] == 36
            assert frame["serialize_ms"] < 15.0
            assert frame["pelvis_z"] > 0.65
        finally:
            tcp_srv.close()
            await tcp_srv.wait_closed()

    asyncio.run(_run())

    # Verify static replay JSON export (used by GitHub Pages)
    replay_path = export_replay_json(tmp_path / "demo_replay.json", chore="open_drawer", sample_hz=10.0)
    assert replay_path.is_file()
    rep = json.loads(replay_path.read_text(encoding="utf-8"))
    assert rep["result"]["ok"] is True
    assert len(rep["frames"]) >= 10
