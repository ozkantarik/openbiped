"""Deterministic 500 Hz MuJoCo physics engine wrapper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, load_spec
from sim.disturbance import DisturbanceScheduler
from sim.domain_rand import DomainRandomizer


def quat_wxyz_to_rpy(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to roll-pitch-yaw (rad)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = float(np.clip(sinp, -1.0, 1.0))
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw], dtype=np.float64)


@dataclass
class SimObservation:
    """Single-step sensor and kinematic observation."""

    time_s: float
    q: np.ndarray
    dq: np.ndarray
    tau_applied: np.ndarray
    imu_gyro: np.ndarray
    imu_acc: np.ndarray
    pelvis_pos: np.ndarray
    pelvis_quat: np.ndarray
    pelvis_linvel: np.ndarray
    pelvis_rpy: np.ndarray
    left_foot_contacts: np.ndarray
    right_foot_contacts: np.ndarray
    left_grf_z: float
    right_grf_z: float
    com_pos: np.ndarray
    com_vel: np.ndarray


class MuJoCoEngine:
    """Deterministic 500 Hz MuJoCo wrapper with configurable PD decimation."""

    def __init__(
        self,
        scene_path: Path | None = None,
        spec_path: Path = DEFAULT_SPEC_PATH,
        domain_randomizer: DomainRandomizer | None = None,
        disturbance: DisturbanceScheduler | None = None,
    ) -> None:
        self.spec = load_spec(spec_path)
        self.scene_path = scene_path or (REPO_ROOT / "description" / "mjcf" / "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.decimation = max(1, int(round(self.spec["simulation"]["high_level_dt_s"] / self.dt)))

        self.joint_names = [j["name"] for j in self.spec["joints"]]
        self.nu = len(self.joint_names)
        self.default_q = np.array([j["default_q"] for j in self.spec["joints"]], dtype=np.float64)
        self.default_kp = np.array([j["kp"] for j in self.spec["joints"]], dtype=np.float64)
        self.default_kd = np.array([j["kd"] for j in self.spec["joints"]], dtype=np.float64)
        families = self.spec["actuator_families"]
        self.torque_limits = np.array(
            [families[j["family"]]["peak_torque_nm"] for j in self.spec["joints"]],
            dtype=np.float64,
        )
        self.q_min = np.array([j["range_rad"][0] for j in self.spec["joints"]], dtype=np.float64)
        self.q_max = np.array([j["range_rad"][1] for j in self.spec["joints"]], dtype=np.float64)

        self.domain_rand = domain_randomizer or DomainRandomizer()
        self.disturbance = disturbance or DisturbanceScheduler()
        self._cmd_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._last_tau = np.zeros(self.nu, dtype=np.float64)
        self._prev_com = np.zeros(3, dtype=np.float64)

        # Cache sensor addresses
        self._gyro_adr, self._gyro_dim = self._sensor_slice("imu_gyro")
        self._acc_adr, self._acc_dim = self._sensor_slice("imu_acc")
        self._left_touch_slices = [
            self._sensor_slice(f"left_foot_sensor_{tag}_touch") for tag in ("fl", "fr", "bl", "br")
        ]
        self._right_touch_slices = [
            self._sensor_slice(f"right_foot_sensor_{tag}_touch") for tag in ("fl", "fr", "bl", "br")
        ]

        # Cache foot geom ids for exact GRF calculation
        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._left_foot_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"left_foot_pad_{tag}")
            for tag in ("fl", "fr", "bl", "br")
        }
        self._right_foot_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"right_foot_pad_{tag}")
            for tag in ("fl", "fr", "bl", "br")
        }

    def _sensor_slice(self, name: str) -> tuple[int, int]:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise KeyError(f"Sensor not found in MJCF: {name}")
        return int(self.model.sensor_adr[sid]), int(self.model.sensor_dim[sid])

    def reset(self, keyframe: str = "stand", z_offset: float = 0.0) -> SimObservation:
        self.domain_rand.apply_to_model(self.model)
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
        if z_offset != 0.0:
            self.data.qpos[2] += z_offset
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        self._cmd_queue.clear()
        self._last_tau.fill(0.0)
        mujoco.mj_forward(self.model, self.data)
        self._prev_com = self.data.subtree_com[1].copy()
        return self.observe()

    def _compute_foot_grf_z(self) -> tuple[float, float]:
        left_z = 0.0
        right_z = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if self._floor_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == self._floor_geom_id else g1
            is_left = other in self._left_foot_geoms
            is_right = other in self._right_foot_geoms
            if not (is_left or is_right):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            # Contact frame x-axis is contact normal (from geom1 to geom2).
            normal = con.frame[:3]
            sign = 1.0 if g1 == self._floor_geom_id else -1.0
            world_fz = float(sign * c_force[0] * normal[2])
            if is_left:
                left_z += max(0.0, world_fz)
            else:
                right_z += max(0.0, world_fz)
        return left_z, right_z

    def observe(self) -> SimObservation:
        q_raw = self.data.qpos[7 : 7 + self.nu].copy()
        dq_raw = self.data.qvel[6 : 6 + self.nu].copy()
        gyro_raw = self.data.sensordata[self._gyro_adr : self._gyro_adr + 3].copy()
        acc_raw = self.data.sensordata[self._acc_adr : self._acc_adr + 3].copy()
        q, dq, gyro, acc = self.domain_rand.add_sensor_noise(q_raw, dq_raw, gyro_raw, acc_raw)

        pelvis_pos = self.data.qpos[:3].copy()
        pelvis_quat = self.data.qpos[3:7].copy()
        pelvis_linvel = self.data.qvel[:3].copy()
        pelvis_rpy = quat_wxyz_to_rpy(pelvis_quat)

        l_touch = np.array([self.data.sensordata[a] for a, _ in self._left_touch_slices], dtype=np.float64)
        r_touch = np.array([self.data.sensordata[a] for a, _ in self._right_touch_slices], dtype=np.float64)
        l_grf, r_grf = self._compute_foot_grf_z()

        com_pos = self.data.subtree_com[1].copy()
        com_vel = (com_pos - self._prev_com) / self.dt if self.data.time > 0 else np.zeros(3, dtype=np.float64)

        return SimObservation(
            time_s=float(self.data.time),
            q=q,
            dq=dq,
            tau_applied=self._last_tau.copy(),
            imu_gyro=gyro,
            imu_acc=acc,
            pelvis_pos=pelvis_pos,
            pelvis_quat=pelvis_quat,
            pelvis_linvel=pelvis_linvel,
            pelvis_rpy=pelvis_rpy,
            left_foot_contacts=l_touch,
            right_foot_contacts=r_touch,
            left_grf_z=l_grf,
            right_grf_z=r_grf,
            com_pos=com_pos,
            com_vel=com_vel,
        )

    def step_pd(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray | None = None,
        kp: np.ndarray | None = None,
        kd: np.ndarray | None = None,
        t_ff: np.ndarray | None = None,
    ) -> SimObservation:
        """Execute one 500 Hz physics step using joint-space PD + feedforward torque."""
        if dq_des is None:
            dq_des = np.zeros(self.nu, dtype=np.float64)
        if kp is None:
            kp = self.default_kp
        if kd is None:
            kd = self.default_kd
        if t_ff is None:
            t_ff = np.zeros(self.nu, dtype=np.float64)

        # CAN-FD MIT-mode setpoint bus latency (on-drive local PD uses instantaneous motor encoder)
        pkt = (q_des.copy(), dq_des.copy(), kp.copy(), kd.copy(), t_ff.copy())
        self._cmd_queue.append(pkt)
        if len(self._cmd_queue) > self.domain_rand.delay_steps + 1:
            self._cmd_queue.popleft()
        qd, dqd, kpd, kdd, tffd = (
            self._cmd_queue[0] if len(self._cmd_queue) > self.domain_rand.delay_steps else pkt
        )

        q_curr = self.data.qpos[7 : 7 + self.nu]
        dq_curr = self.data.qvel[6 : 6 + self.nu]
        q_err = qd - q_curr
        if len(self.domain_rand.backlash_rad) == self.nu:
            half_slop = 0.5 * self.domain_rand.backlash_rad
            q_err = np.sign(q_err) * np.maximum(0.0, np.abs(q_err) - half_slop)
        tau_cmd = kpd * q_err + kdd * (dqd - dq_curr) + tffd
        tau_cmd = np.clip(tau_cmd, -self.torque_limits, self.torque_limits)
        tau_effective = np.clip(tau_cmd * self.domain_rand.motor_scale, -self.torque_limits, self.torque_limits)

        # Apply external disturbance wrenches
        self.data.xfrc_applied[:] = 0.0
        for bname, (f_xyz, t_xyz) in self.disturbance.active_wrenches(float(self.data.time)).items():
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self.data.xfrc_applied[bid, :3] = f_xyz
                self.data.xfrc_applied[bid, 3:] = t_xyz

        self._prev_com = self.data.subtree_com[1].copy()
        self.data.ctrl[:] = tau_effective
        self._last_tau = tau_effective.copy()
        mujoco.mj_step(self.model, self.data)
        return self.observe()
