"""Zero-GPU/X11 live WebGL studio server & static replay exporter over stdlib asyncio HTTP+WebSocket."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
import threading
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from cognitive.household_planner import LAUNDRY_WARDROBE_CHORES
from cognitive.spatial_memory import SpatialMemory
from control.balance_controller import BalanceTargets, WholeBodyBalanceController
from control.gait_planner import LIPMGaitPlanner
from control.household_tasks import HouseholdChoreExecutor
from control.state_estimator import FloatingBaseEstimator
from hal.interface import ActuatorCommand, MuJoCoHAL
from perception.camera import EgocentricDepthCamera
from sim.household_env import HouseholdSimEnv


def _scene_for_chore(chore: str) -> str:
    return "laundry_wardrobe" if chore in LAUNDRY_WARDROBE_CHORES else "kitchen"

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_scene_schema(model: mujoco.MjModel) -> dict[str, Any]:
    """Extract static MuJoCo geometry metadata (types, sizes, rgba) once for Three.js scene setup."""
    geoms: list[dict[str, Any]] = []
    for gid in range(model.ngeom):
        gtype_id = int(model.geom_type[gid])
        gtype_map = {
            int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_BOX): "box",
        }
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        geoms.append(
            {
                "id": gid,
                "name": name,
                "type": gtype_map.get(gtype_id, "box"),
                "size": [round(float(x), 5) for x in model.geom_size[gid]],
                "rgba": [round(float(x), 3) for x in model.geom_rgba[gid]],
            }
        )
    return {
        "ngeom": int(model.ngeom),
        "nu": int(model.nu),
        "geoms": geoms,
    }


def extract_frame_packet(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hal: MuJoCoHAL,
    cam: EgocentricDepthCamera | None = None,
    include_depth: bool = True,
) -> dict[str, Any]:
    """Serialize live simulation geom transforms, depth image, and safety telemetry in < 2 ms."""
    t0 = time.perf_counter()
    pos_list = [[round(float(x), 4) for x in data.geom_xpos[g]] for g in range(model.ngeom)]
    mat_list = [[round(float(x), 4) for x in data.geom_xmat[g]] for g in range(model.ngeom)]

    obs = hal._last_obs
    depth_payload: dict[str, Any] | None = None
    if include_depth and cam is not None:
        df = cam.capture(data, add_noise=False)
        depth_clipped = np.where(df.depth_m > 0.0, np.clip(df.depth_m, 0.0, 2.0), 2.0)
        u8 = np.clip((1.0 - depth_clipped / 2.0) * 255.0, 0, 255).astype(np.uint8)
        depth_payload = {
            "w": df.width,
            "h": df.height,
            "b64_u8": base64.b64encode(u8.tobytes()).decode("ascii"),
        }

    serialize_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "t": round(float(obs.time_s), 3),
        "ngeom": int(model.ngeom),
        "com": [round(float(x), 4) for x in obs.com_pos],
        "pelvis_z": round(float(obs.pelvis_pos[2]), 4),
        "rpy_deg": [round(float(np.degrees(x)), 2) for x in obs.pelvis_rpy],
        "max_torque_nm": round(float(np.max(np.abs(obs.tau_applied))), 2),
        "max_temp_c": round(float(np.max(hal.safety.temps_c)), 2),
        "estopped": bool(hal.safety.estopped),
        "grf_l": round(float(obs.left_grf_z), 1),
        "grf_r": round(float(obs.right_grf_z), 1),
        "geom_pos": pos_list,
        "geom_xmat": mat_list,
        "depth": depth_payload,
        "serialize_ms": round(serialize_ms, 3),
    }


def _ws_encode_text(text: str) -> bytes:
    payload = text.encode("utf-8")
    n = len(payload)
    if n < 126:
        header = bytes([0x81, n])
    elif n < 65536:
        header = struct.pack("!BBH", 0x81, 126, n)
    else:
        header = struct.pack("!BBQ", 0x81, 127, n)
    return header + payload


class LiveStudioServer:
    """Interactive headless MuJoCo + WebGL Three.js Studio (zero OpenGL/X11 required)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.scene_name = "kitchen"
        self.memory = SpatialMemory()
        self._lock = threading.Lock()
        self._busy_chore = False
        self._push_ticks_remaining = 0
        self._push_force = np.zeros(3, dtype=np.float64)
        self._cmd_vel = [0.0, 0.0, 0.0]
        self._pelvis_z_cmd: float | None = None
        self._gait_t0: float | None = None
        self._recording = False
        self._rec_task = "studio_teleop_demo"
        self._rec_states: list[np.ndarray] = []
        self._rec_actions: list[np.ndarray] = []
        self._rec_ts: list[float] = []
        self._init_scene("kitchen")

    def _init_scene(self, scene_name: str) -> None:
        self.scene_name = scene_name
        self.env = HouseholdSimEnv(scene=scene_name)
        self.hal = MuJoCoHAL(engine=self.env.engine)
        self.chore_exec = HouseholdChoreExecutor(env=self.env, hal=self.hal)
        self.cam = EgocentricDepthCamera(self.env.engine.model, width=48, height=36)
        self.est = FloatingBaseEstimator(self.chore_exec.kin, dt=self.env.engine.dt)
        self.ctrl = WholeBodyBalanceController(self.chore_exec.kin)
        self.gait = LIPMGaitPlanner(self.chore_exec.kin)
        self.schema = build_scene_schema(self.env.engine.model)
        self._reset_sim()

    def _reset_sim(self, randomize: bool = False) -> None:
        rng = np.random.default_rng(int(time.time() * 1000) & 0xFFFF)
        jitter = None
        yaw_off = 0.0
        if randomize:
            jitter = {
                "cup": (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.04, 0.04))),
                "sponge": (float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.04, 0.04))),
                "laundry_box": (float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.03, 0.03))),
            }
            yaw_off = float(np.radians(rng.uniform(-10.0, 10.0)))
        snap = self.env.reset(pelvis_yaw_offset_rad=yaw_off, object_jitter=jitter)
        self.hal._last_obs = snap.robot_obs
        self.hal.safety.reset_estop()
        self.hal.safety.heartbeat(snap.time_s)
        self.est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy)
        self._cmd_vel = [0.0, 0.0, 0.0]
        self._pelvis_z_cmd = None
        self._gait_t0 = None
        self.gait.reset()

    def step_physics(self, n_steps: int = 10) -> dict[str, Any]:
        with self._lock:
            if not self._busy_chore:
                tgt = BalanceTargets(q_des=self.chore_exec.kin.default_q.copy(), target_yaw_rad=float(self.est.rpy[2]))
                vel_active = any(abs(v) > 1e-4 for v in self._cmd_vel)
                teleop_active = vel_active or (self._pelvis_z_cmd is not None)
                last_qc: np.ndarray | None = None
                last_st = None
                for _ in range(n_steps):
                    if self._push_ticks_remaining > 0:
                        torso_bid = mujoco.mj_name2id(self.env.engine.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
                        self.env.engine.data.xfrc_applied[torso_bid, :3] = self._push_force
                        self._push_ticks_remaining -= 1
                    else:
                        torso_bid = mujoco.mj_name2id(self.env.engine.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
                        self.env.engine.data.xfrc_applied[torso_bid, :] = 0.0
                    obs = self.hal._last_obs
                    st = self.est.update(
                        obs.imu_gyro, obs.imu_acc, obs.q, obs.dq, obs.left_foot_contacts, obs.right_foot_contacts
                    )
                    if vel_active:
                        if self._gait_t0 is None:
                            self._gait_t0 = float(obs.time_s)
                        qc, dqc, kp, kd, tff = self.gait.step(
                            obs.time_s - self._gait_t0,
                            obs.q,
                            obs.dq,
                            obs.imu_gyro,
                            st,
                            vx_cmd=self._cmd_vel[0],
                            vy_cmd=self._cmd_vel[1],
                            wz_cmd=self._cmd_vel[2],
                            pelvis_z_m=self._pelvis_z_cmd,
                        )
                    elif teleop_active:
                        # Static height crouch without marching in place when cmd_vel == [0, 0, 0]
                        self._gait_t0 = None
                        crouch_tgt = self.gait.compute_targets(
                            0.27,
                            vx_cmd=0.0,
                            settle_time_s=0.45,
                            est=st,
                            q_curr=obs.q,
                            pelvis_z_m=self._pelvis_z_cmd,
                        )
                        qc, dqc, kp, kd, tff = self.ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, crouch_tgt)
                    else:
                        self._gait_t0 = None
                        qc, dqc, kp, kd, tff = self.ctrl.step(obs.q, obs.dq, obs.imu_gyro, st, tgt)
                    last_qc, last_st = qc, st
                    self.hal.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))
                if self._recording and last_qc is not None and last_st is not None:
                    cur = self.hal._last_obs
                    target_pz = self.gait.cfg.nominal_pelvis_z_m if self._pelvis_z_cmd is None else float(self._pelvis_z_cmd)
                    t_rel = float(cur.time_s) - (self._gait_t0 if self._gait_t0 is not None else float(cur.time_s))
                    ph = ((t_rel % self.gait.cfg.step_period_s) / self.gait.cfg.step_period_s) * 2.0 * np.pi
                    self._rec_states.append(
                        np.concatenate(
                            [cur.q, cur.dq, last_st.rpy, [float(last_st.pelvis_pos[2]), self._cmd_vel[0], target_pz, np.sin(ph), np.cos(ph)]]
                        ).astype(np.float32)
                    )
                    self._rec_actions.append(last_qc.astype(np.float32))
                    self._rec_ts.append(float(cur.time_s))
            return extract_frame_packet(self.env.engine.model, self.env.engine.data, self.hal, self.cam, include_depth=True)

    def handle_action(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        if action == "push":
            fy = float(payload.get("fy", 25.0))
            fx = float(payload.get("fx", 0.0))
            with self._lock:
                self._push_force[:] = [fx, fy, 0.0]
                self._push_ticks_remaining = int(round(0.12 / self.env.engine.dt))
            return {"ok": True, "action": "push", "force": [fx, fy, 0.0]}
        if action == "randomize":
            with self._lock:
                self._reset_sim(randomize=True)
            return {"ok": True, "action": "randomize"}
        if action == "reset":
            with self._lock:
                self._reset_sim(randomize=False)
            return {"ok": True, "action": "reset"}
        if action == "cmd_vel":
            with self._lock:
                self._cmd_vel = [
                    float(np.clip(float(payload.get("vx", 0.0)), -0.25, 0.25)),
                    float(np.clip(float(payload.get("vy", 0.0)), -0.10, 0.10)),
                    float(np.clip(float(payload.get("wz", 0.0)), -0.50, 0.50)),
                ]
                if "pelvis_z_m" in payload:
                    pz = payload["pelvis_z_m"]
                    self._pelvis_z_cmd = None if pz is None else float(np.clip(float(pz), 0.58, 0.7438))
                if not any(abs(v) > 1e-4 for v in self._cmd_vel) and self._pelvis_z_cmd is None:
                    self._gait_t0 = None
                    self.gait.reset()
            return {"ok": True, "action": "cmd_vel", "cmd_vel": self._cmd_vel, "pelvis_z_m": self._pelvis_z_cmd}
        if action == "squat":
            with self._lock:
                pz = payload.get("pelvis_z_m")
                self._pelvis_z_cmd = None if pz is None else float(np.clip(float(pz), 0.58, 0.7438))
            return {"ok": True, "action": "squat", "pelvis_z_m": self._pelvis_z_cmd}
        if action == "record_demo":
            enable = bool(payload.get("enabled", not self._recording))
            with self._lock:
                self._recording = enable
                if enable:
                    self._rec_task = str(payload.get("task", "studio_teleop_demo"))
                    self._rec_states.clear()
                    self._rec_actions.clear()
                    self._rec_ts.clear()
            return {"ok": True, "action": "record_demo", "recording": self._recording}
        if action == "save_lerobot":
            from learning.lerobot_bridge import LeRobotDatasetExporter

            with self._lock:
                self._recording = False
                if not self._rec_states:
                    return {"ok": False, "error": "No recorded frames to export"}
                exp = LeRobotDatasetExporter(Path(payload.get("out_dir", "artifacts/lerobot_dataset")))
                ep_idx = exp.add_episode(
                    states=np.stack(self._rec_states, axis=0),
                    actions=np.stack(self._rec_actions, axis=0),
                    task=str(payload.get("task", self._rec_task)),
                    timestamps_s=np.asarray(self._rec_ts, dtype=np.float32),
                )
                n_frames = len(self._rec_states)
                self._rec_states.clear()
                self._rec_actions.clear()
                self._rec_ts.clear()
            return {"ok": True, "action": "save_lerobot", "episode_index": ep_idx, "frames": n_frames}
        if action == "estop":
            with self._lock:
                self.hal.estop("studio_ui_estop")
            return {"ok": True, "action": "estop"}
        if action == "chore":
            chore_name = str(payload.get("chore", "pick_and_place_cup"))
            item_q = payload.get("item")
            target_scene = _scene_for_chore(chore_name)

            def _bg_chore() -> None:
                with self._lock:
                    self._busy_chore = True
                    if target_scene != self.scene_name:
                        self._init_scene(target_scene)
                try:
                    from cognitive.household_planner import HouseholdPlanner
                    from control.laundry_wardrobe_tasks import LaundryWardrobeExecutor

                    if target_scene == "laundry_wardrobe":
                        ex: Any = LaundryWardrobeExecutor(env=self.env, hal=self.hal, memory=self.memory)
                    else:
                        ex = self.chore_exec
                    HouseholdPlanner(ex, memory=self.memory).run_chore(chore_name, item=item_q)
                finally:
                    with self._lock:
                        self._busy_chore = False

            threading.Thread(target=_bg_chore, daemon=True).start()
            return {"ok": True, "action": "chore_started", "chore": chore_name, "scene": target_scene}
        return {"ok": False, "error": f"Unknown action: {action}"}

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await asyncio.wait_for(reader.read(8192), timeout=5.0)
            if not raw:
                writer.close()
                return
            head, _, body = raw.partition(b"\r\n\r\n")
            lines = head.decode("utf-8", errors="ignore").split("\r\n")
            req_line = lines[0].split(" ")
            if len(req_line) < 2:
                writer.close()
                return
            method, path = req_line[0], req_line[1].split("?")[0]
            headers = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                key = headers["sec-websocket-key"]
                accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
                resp_hdr = (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                )
                writer.write(resp_hdr.encode("ascii"))
                await writer.drain()
                while True:
                    pkt = self.step_physics(n_steps=8)
                    writer.write(_ws_encode_text(json.dumps(pkt)))
                    await writer.drain()
                    await asyncio.sleep(0.035)

            def _send_json(obj: Any, status: str = "200 OK") -> None:
                data = json.dumps(obj).encode("utf-8")
                hdr = (
                    f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(data)}\r\nAccess-Control-Allow-Origin: *\r\n\r\n"
                )
                writer.write(hdr.encode("ascii") + data)

            if method == "GET" and (path == "/" or path == "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                hdr = f"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(html)}\r\n\r\n"
                writer.write(hdr.encode("ascii") + html)
            elif method == "GET" and path == "/api/schema":
                _send_json(self.schema)
            elif method == "GET" and path == "/api/frame":
                _send_json(self.step_physics(n_steps=10))
            elif method == "POST" and path.startswith("/api/action/"):
                act = path.split("/api/action/", 1)[1]
                payload = json.loads(body.decode("utf-8")) if body else {}
                _send_json(self.handle_action(act, payload))
            else:
                _send_json({"error": "Not found"}, status="404 Not Found")
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    async def start_async(self) -> asyncio.AbstractServer:
        srv = await asyncio.start_server(self._handle_client, self.host, self.port)
        sock = srv.sockets[0]
        self.port = int(sock.getsockname()[1])
        return srv

    def serve_forever(self) -> None:
        async def _main() -> None:
            srv = await self.start_async()
            print(f"OpenBiped LiveStudio running at http://{self.host}:{self.port} (zero GPU/X11 required)")
            async with srv:
                await srv.serve_forever()

        asyncio.run(_main())


def _run_locomotion_replay(chore: str, env: HouseholdSimEnv, hal: MuJoCoHAL) -> dict[str, Any]:
    """Execute verified DCM walking or standing push-recovery rollout inside HouseholdSimEnv."""
    from control.balance_controller import BalanceTargets, WholeBodyBalanceController
    from control.gait_planner import LIPMGaitPlanner
    from control.kinematics import HumanoidKinematics
    from control.state_estimator import FloatingBaseEstimator
    from sim.disturbance import DisturbanceScheduler, PushEvent

    kin = HumanoidKinematics()
    est = FloatingBaseEstimator(kin, dt=env.engine.dt)
    if chore == "dcm_walk_push":
        env.engine.disturbance = DisturbanceScheduler([PushEvent(start_s=2.0, duration_s=0.1, force_xyz=(0.0, 15.0, 0.0))])
        snap = env.reset(pelvis_x_offset=-0.80)
        hal._last_obs = snap.robot_obs
        hal.safety.reset_estop()
        hal.safety.heartbeat(snap.time_s)
        est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy, init_xy=(-0.80, 0.0))
        gait = LIPMGaitPlanner(kin)
        gait.reset()
        max_tilt = 0.0
        min_z = float(snap.robot_obs.pelvis_pos[2])
        for _ in range(int(round(4.6 / env.engine.dt))):
            o = hal._last_obs
            st = est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)
            qc, dqc, kp, kd, tff = gait.step(o.time_s, o.q, o.dq, o.imu_gyro, st, vx_cmd=0.13)
            hal.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))
            o2 = hal._last_obs
            max_tilt = max(max_tilt, float(np.degrees(max(abs(o2.pelvis_rpy[0]), abs(o2.pelvis_rpy[1])))))
            min_z = min(min_z, float(o2.pelvis_pos[2]))
        return {
            "ok": not hal.safety.estopped and max_tilt < 15.0 and min_z > 0.65,
            "chore": chore,
            "max_tilt_deg": round(max_tilt, 2),
            "min_pelvis_z_m": round(min_z, 4),
            "forward_m": round(float(hal._last_obs.pelvis_pos[0]) + 0.80, 3),
        }

    # standing_push: 10s-style lateral (+25 N) and frontal (+25 N) push recovery showcase
    env.engine.disturbance = DisturbanceScheduler(
        [
            PushEvent(start_s=1.2, duration_s=0.1, force_xyz=(0.0, 25.0, 0.0)),
            PushEvent(start_s=3.2, duration_s=0.1, force_xyz=(25.0, 0.0, 0.0)),
        ]
    )
    snap = env.reset(pelvis_x_offset=-0.30)
    hal._last_obs = snap.robot_obs
    hal.safety.reset_estop()
    hal.safety.heartbeat(snap.time_s)
    est.reset(init_z=float(snap.robot_obs.pelvis_pos[2]), init_rpy=snap.robot_obs.pelvis_rpy, init_xy=(-0.30, 0.0))
    ctrl = WholeBodyBalanceController(kin)
    tgt = BalanceTargets(q_des=kin.default_q.copy())
    max_tilt = 0.0
    min_z = float(snap.robot_obs.pelvis_pos[2])
    for _ in range(int(round(5.2 / env.engine.dt))):
        o = hal._last_obs
        st = est.update(o.imu_gyro, o.imu_acc, o.q, o.dq, o.left_foot_contacts, o.right_foot_contacts)
        qc, dqc, kp, kd, tff = ctrl.step(o.q, o.dq, o.imu_gyro, st, tgt)
        hal.write_commands(ActuatorCommand(q_des=qc, dq_des=dqc, kp=kp, kd=kd, t_ff=tff))
        o2 = hal._last_obs
        max_tilt = max(max_tilt, float(np.degrees(max(abs(o2.pelvis_rpy[0]), abs(o2.pelvis_rpy[1])))))
        min_z = min(min_z, float(o2.pelvis_pos[2]))
    return {
        "ok": not hal.safety.estopped and max_tilt < 15.0 and min_z > 0.65,
        "chore": chore,
        "max_tilt_deg": round(max_tilt, 2),
        "min_pelvis_z_m": round(min_z, 4),
    }


def export_replay_json(
    out_path: Path,
    chore: str = "tidy_kitchen",
    sample_hz: float = 15.0,
    item: str | None = None,
) -> Path:
    """Run a deterministic headless MuJoCo rollout and export a Three.js JSON replay file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene_name = _scene_for_chore(chore)
    env = HouseholdSimEnv(scene=scene_name)
    hal = MuJoCoHAL(engine=env.engine)
    cam = EgocentricDepthCamera(env.engine.model, width=48, height=36)
    if scene_name == "laundry_wardrobe":
        from control.laundry_wardrobe_tasks import LaundryWardrobeExecutor

        ex: Any = LaundryWardrobeExecutor(env=env, hal=hal)
    else:
        ex = HouseholdChoreExecutor(env=env, hal=hal)
    schema = build_scene_schema(env.engine.model)
    frames: list[dict[str, Any]] = []

    stride = max(1, int(round((1.0 / env.engine.dt) / sample_hz)))
    step_counter = {"n": 0}
    orig_write = hal.write_commands

    def _recording_write(cmd: ActuatorCommand, refresh_heartbeat: bool = True) -> None:
        orig_write(cmd, refresh_heartbeat=refresh_heartbeat)
        step_counter["n"] += 1
        if step_counter["n"] % stride == 0:
            frames.append(
                extract_frame_packet(
                    env.engine.model,
                    env.engine.data,
                    hal,
                    cam,
                    include_depth=(len(frames) % 3 == 0),
                )
            )

    hal.write_commands = _recording_write  # type: ignore[method-assign]
    if chore in ("dcm_walk_push", "standing_push"):
        res = _run_locomotion_replay(chore, env, hal)
    else:
        from cognitive.household_planner import HouseholdPlanner

        res = HouseholdPlanner(ex).run_chore(chore, item=item)
    payload = {
        "version": "0.3.0",
        "chore": chore,
        "result": res,
        "sample_hz": sample_hz,
        "schema": schema,
        "frames": frames,
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path
