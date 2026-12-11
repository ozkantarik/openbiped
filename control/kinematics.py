"""Analytical Forward Kinematics, Damped Least-Squares IK, CoM, and Jacobians (Series 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from description.generator import DEFAULT_SPEC_PATH, load_spec


def _rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Small-angle 3D orientation error vector from R_cur to R_des in base frame."""
    R_err = R_des @ R_cur.T
    return 0.5 * np.array(
        [
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ],
        dtype=np.float64,
    )


class HumanoidKinematics:
    """Parametric analytical FK, IK, CoM, and Jacobians in pelvis frame."""

    def __init__(self, spec_path: Path = DEFAULT_SPEC_PATH) -> None:
        self.spec: dict[str, Any] = load_spec(spec_path)
        self.dims = self.spec["dimensions"]
        self.masses = self.spec["masses_kg"]
        self.joint_names = [j["name"] for j in self.spec["joints"]]
        self.nu = len(self.joint_names)
        self.jidx = {name: i for i, name in enumerate(self.joint_names)}
        self.q_min = np.array([j["range_rad"][0] for j in self.spec["joints"]], dtype=np.float64)
        self.q_max = np.array([j["range_rad"][1] for j in self.spec["joints"]], dtype=np.float64)
        self.default_q = np.array([j["default_q"] for j in self.spec["joints"]], dtype=np.float64)
        self.total_mass = float(self.spec["robot"]["total_target_mass_kg"])

        self.leg_indices = {
            side: [
                self.jidx[f"{side}_hip_yaw"],
                self.jidx[f"{side}_hip_roll"],
                self.jidx[f"{side}_hip_pitch"],
                self.jidx[f"{side}_knee_pitch"],
                self.jidx[f"{side}_ankle_pitch"],
                self.jidx[f"{side}_ankle_roll"],
            ]
            for side in ("left", "right")
        }
        self.arm_indices = {
            side: [
                self.jidx[f"{side}_shoulder_pitch"],
                self.jidx[f"{side}_shoulder_roll"],
                self.jidx[f"{side}_shoulder_yaw"],
                self.jidx[f"{side}_elbow_pitch"],
                self.jidx[f"{side}_wrist_yaw"],
                self.jidx[f"{side}_wrist_pitch"],
            ]
            for side in ("left", "right")
        }
        self.gripper_indices = {
            side: [
                self.jidx[f"{side}_finger_left"],
                self.jidx[f"{side}_finger_right"],
            ]
            for side in ("left", "right")
        }

    def leg_fk(self, side: str, q_leg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute foot_site (pos_3, rot_3x3) in pelvis frame from 6 leg joint angles."""
        sign = 1.0 if side == "left" else -1.0
        d = self.dims
        p = np.array([0.0, sign * d["hip_offset_y_m"], d["hip_offset_z_m"]], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)

        R = R @ _rotz(float(q_leg[0]))
        R = R @ _rotx(float(q_leg[1]))
        R = R @ _roty(float(q_leg[2]))
        p = p + R @ np.array([0.0, 0.0, -d["thigh_length_m"]], dtype=np.float64)
        R = R @ _roty(float(q_leg[3]))
        p = p + R @ np.array([0.0, 0.0, -d["shin_length_m"]], dtype=np.float64)
        R = R @ _roty(float(q_leg[4]))
        R = R @ _rotx(float(q_leg[5]))
        p_site = p + R @ np.array([d["foot_forward_offset_m"], 0.0, -d["ankle_height_m"]], dtype=np.float64)
        return p_site, R

    def foot_pose(self, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.leg_fk(side, q[self.leg_indices[side]])

    def _torso_frame(self, waist_yaw: float, waist_pitch: float) -> tuple[np.ndarray, np.ndarray]:
        d = self.dims
        p_wy = np.array([0.0, 0.0, d["waist_offset_z_m"]], dtype=np.float64)
        R_wy = _rotz(float(waist_yaw))
        p_wp = p_wy + R_wy @ np.array([0.0, 0.0, d["waist_pitch_offset_z_m"]], dtype=np.float64)
        R_torso = R_wy @ _roty(float(waist_pitch))
        return p_wp, R_torso

    def arm_fk(
        self,
        side: str,
        q_arm: np.ndarray,
        waist_yaw: float = 0.0,
        waist_pitch: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute hand_site (pos_3, rot_3x3) in pelvis frame from 6-DoF arm + waist."""
        sign = 1.0 if side == "left" else -1.0
        d = self.dims
        p_torso, R = self._torso_frame(waist_yaw, waist_pitch)
        p = p_torso + R @ np.array([0.0, sign * d["shoulder_offset_y_m"], d["shoulder_offset_z_m"]], dtype=np.float64)

        R = R @ _roty(float(q_arm[0]))
        R = R @ _rotx(float(q_arm[1]))
        R = R @ _rotz(float(q_arm[2]))
        p = p + R @ np.array([0.0, 0.0, -d["upper_arm_length_m"]], dtype=np.float64)
        R = R @ _roty(float(q_arm[3]))
        p = p + R @ np.array([0.0, 0.0, -d["forearm_length_m"]], dtype=np.float64)
        R = R @ _rotz(float(q_arm[4]))
        R = R @ _roty(float(q_arm[5]))
        p_site = p + R @ np.array([0.0, 0.0, -d["palm_length_m"]], dtype=np.float64)
        return p_site, R

    def hand_pose(self, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.arm_fk(
            side,
            q[self.arm_indices[side]],
            float(q[self.jidx["waist_yaw"]]),
            float(q[self.jidx["waist_pitch"]]),
        )

    def head_camera_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute head_camera_site (pos_3, rot_3x3) in pelvis frame from joint angles q."""
        d = self.dims
        wy = float(q[self.jidx["waist_yaw"]])
        wp = float(q[self.jidx["waist_pitch"]])
        ny = float(q[self.jidx["neck_yaw"]])
        npitch = float(q[self.jidx["neck_pitch"]])
        p_torso, R_torso = self._torso_frame(wy, wp)
        p_neck = p_torso + R_torso @ np.array([0.0, 0.0, d["neck_offset_z_m"]], dtype=np.float64)
        R_neck = R_torso @ _rotz(ny)
        p_head_base = p_neck + R_neck @ np.array([0.0, 0.0, 0.04], dtype=np.float64)
        R_head = R_neck @ _roty(npitch)
        hr = d["head_radius_m"]
        p_cam = p_head_base + R_head @ np.array([hr, 0.0, hr], dtype=np.float64)
        return p_cam, R_head

    def compute_leg_jacobian(self, side: str, q_leg: np.ndarray) -> np.ndarray:
        """Compute 6x6 analytical geometric Jacobian [linear; angular] in pelvis frame."""
        sign = 1.0 if side == "left" else -1.0
        d = self.dims
        p = np.array([0.0, sign * d["hip_offset_y_m"], d["hip_offset_z_m"]], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)

        joint_origins = []
        joint_axes = []

        joint_origins.append(p.copy())
        joint_axes.append(R[:, 2].copy())
        R = R @ _rotz(float(q_leg[0]))

        joint_origins.append(p.copy())
        joint_axes.append(R[:, 0].copy())
        R = R @ _rotx(float(q_leg[1]))

        joint_origins.append(p.copy())
        joint_axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_leg[2]))

        p = p + R @ np.array([0.0, 0.0, -d["thigh_length_m"]], dtype=np.float64)
        joint_origins.append(p.copy())
        joint_axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_leg[3]))

        p = p + R @ np.array([0.0, 0.0, -d["shin_length_m"]], dtype=np.float64)
        joint_origins.append(p.copy())
        joint_axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_leg[4]))

        joint_origins.append(p.copy())
        joint_axes.append(R[:, 0].copy())
        R = R @ _rotx(float(q_leg[5]))

        p_ee = p + R @ np.array([d["foot_forward_offset_m"], 0.0, -d["ankle_height_m"]], dtype=np.float64)

        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            axis_w = joint_axes[i]
            J[:3, i] = np.cross(axis_w, p_ee - joint_origins[i])
            J[3:, i] = axis_w
        return J

    def compute_hand_jacobian(
        self,
        side: str,
        q_arm: np.ndarray,
        waist_yaw: float = 0.0,
        waist_pitch: float = 0.0,
    ) -> np.ndarray:
        """Compute 6x6 analytical Jacobian [linear; angular] of hand_site w.r.t. 6 arm joints."""
        sign = 1.0 if side == "left" else -1.0
        d = self.dims
        p_torso, R = self._torso_frame(waist_yaw, waist_pitch)
        p = p_torso + R @ np.array([0.0, sign * d["shoulder_offset_y_m"], d["shoulder_offset_z_m"]], dtype=np.float64)

        origins = []
        axes = []
        origins.append(p.copy())
        axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_arm[0]))

        origins.append(p.copy())
        axes.append(R[:, 0].copy())
        R = R @ _rotx(float(q_arm[1]))

        origins.append(p.copy())
        axes.append(R[:, 2].copy())
        R = R @ _rotz(float(q_arm[2]))

        p = p + R @ np.array([0.0, 0.0, -d["upper_arm_length_m"]], dtype=np.float64)
        origins.append(p.copy())
        axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_arm[3]))

        p = p + R @ np.array([0.0, 0.0, -d["forearm_length_m"]], dtype=np.float64)
        origins.append(p.copy())
        axes.append(R[:, 2].copy())
        R = R @ _rotz(float(q_arm[4]))

        origins.append(p.copy())
        axes.append(R[:, 1].copy())
        R = R @ _roty(float(q_arm[5]))

        p_ee = p + R @ np.array([0.0, 0.0, -d["palm_length_m"]], dtype=np.float64)

        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            J[:3, i] = np.cross(axes[i], p_ee - origins[i])
            J[3:, i] = axes[i]
        return J

    def compute_com(self, q: np.ndarray) -> np.ndarray:
        """Compute exact whole-body CoM in pelvis frame."""
        d = self.dims
        m = self.masses
        weighted = np.zeros(3, dtype=np.float64)  # pelvis CoM is (0,0,0)

        # Legs
        for side, sign in (("left", 1.0), ("right", -1.0)):
            ql = q[self.leg_indices[side]]
            p = np.array([0.0, sign * d["hip_offset_y_m"], d["hip_offset_z_m"]], dtype=np.float64)
            R = _rotz(float(ql[0]))
            weighted += m["hip_yaw_link"] * p
            R = R @ _rotx(float(ql[1]))
            weighted += m["hip_roll_link"] * p
            R = R @ _roty(float(ql[2]))
            weighted += m["thigh"] * (p + R @ np.array([0.0, 0.0, -0.45 * d["thigh_length_m"]]))
            p = p + R @ np.array([0.0, 0.0, -d["thigh_length_m"]])
            R = R @ _roty(float(ql[3]))
            weighted += m["shin"] * (p + R @ np.array([0.0, 0.0, -0.45 * d["shin_length_m"]]))
            p = p + R @ np.array([0.0, 0.0, -d["shin_length_m"]])
            R = R @ _roty(float(ql[4]))
            weighted += m["ankle_pitch_link"] * p
            R = R @ _rotx(float(ql[5]))
            weighted += m["foot"] * (p + R @ np.array([d["foot_forward_offset_m"], 0.0, -0.6 * d["ankle_height_m"]]))

        # Torso (waist_yaw + waist_pitch)
        wy = float(q[self.jidx["waist_yaw"]])
        wp = float(q[self.jidx["waist_pitch"]])
        p_wy = np.array([0.0, 0.0, d["waist_offset_z_m"]], dtype=np.float64)
        R_wy = _rotz(wy)
        weighted += m["waist_yaw_link"] * (p_wy + R_wy @ np.array([0.0, 0.0, 0.02]))
        p_torso, R_torso = self._torso_frame(wy, wp)
        weighted += m["torso"] * (p_torso + R_torso @ np.array([0.0, 0.0, 0.5 * d["torso_size_xyz_m"][2]]))

        # Arms + Wrist + Parallel Grippers
        fin_l = d["finger_length_m"]
        for side, sign in (("left", 1.0), ("right", -1.0)):
            qa = q[self.arm_indices[side]]
            qg = q[self.gripper_indices[side]]
            p = p_torso + R_torso @ np.array([0.0, sign * d["shoulder_offset_y_m"], d["shoulder_offset_z_m"]])
            R = R_torso @ _roty(float(qa[0]))
            weighted += m["shoulder_pitch_link"] * p
            R = R @ _rotx(float(qa[1]))
            weighted += m["shoulder_roll_link"] * p
            R = R @ _rotz(float(qa[2]))
            weighted += m["upper_arm"] * (p + R @ np.array([0.0, 0.0, -0.5 * d["upper_arm_length_m"]]))
            p = p + R @ np.array([0.0, 0.0, -d["upper_arm_length_m"]])
            R = R @ _roty(float(qa[3]))
            weighted += m["forearm"] * (p + R @ np.array([0.0, 0.0, -0.5 * d["forearm_length_m"]]))
            p = p + R @ np.array([0.0, 0.0, -d["forearm_length_m"]])
            R = R @ _rotz(float(qa[4]))
            weighted += m["wrist_yaw_link"] * p
            R = R @ _roty(float(qa[5]))
            weighted += m["hand_palm"] * (p + R @ np.array([0.0, 0.0, -0.02]))
            z_fin_base = -0.035 - 0.5 * fin_l
            weighted += m["finger"] * (p + R @ np.array([0.0, float(qg[0]), z_fin_base]))
            weighted += m["finger"] * (p + R @ np.array([0.0, -float(qg[1]), z_fin_base]))

        # Head
        ny = float(q[self.jidx["neck_yaw"]])
        npitch = float(q[self.jidx["neck_pitch"]])
        p_neck = p_torso + R_torso @ np.array([0.0, 0.0, d["neck_offset_z_m"]])
        R_neck = R_torso @ _rotz(ny)
        weighted += 0.1 * (p_neck + R_neck @ np.array([0.0, 0.0, 0.02]))
        p_head_base = p_neck + R_neck @ np.array([0.0, 0.0, 0.04])
        R_head = R_neck @ _roty(npitch)
        weighted += (m["head"] - 0.1) * (p_head_base + R_head @ np.array([0.0, 0.0, d["head_radius_m"]]))

        return weighted / self.total_mass

    def compute_com_jacobian(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Compute 3xN CoM Jacobian in pelvis frame via central differences."""
        J = np.zeros((3, self.nu), dtype=np.float64)
        q_work = q.copy()
        for i in range(self.nu):
            q_work[i] = q[i] + eps
            c_plus = self.compute_com(q_work)
            q_work[i] = q[i] - eps
            c_minus = self.compute_com(q_work)
            q_work[i] = q[i]
            J[:, i] = (c_plus - c_minus) / (2.0 * eps)
        return J

    def solve_leg_ik(
        self,
        side: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        max_iter: int = 80,
        tol: float = 1e-5,
        damping: float = 1e-3,
    ) -> tuple[np.ndarray, float]:
        """Damped least-squares IK for a 6-DoF leg returning (q_leg, pos_error_m)."""
        idx = self.leg_indices[side]
        q_leg = (self.default_q[idx] if q_init is None else q_init[idx]).copy()
        q_lo, q_hi = self.q_min[idx], self.q_max[idx]
        R_des = np.eye(3, dtype=np.float64) if target_rot is None else target_rot

        for _ in range(max_iter):
            p_cur, R_cur = self.leg_fk(side, q_leg)
            ep = target_pos - p_cur
            eo = rotation_error_vec(R_cur, R_des)
            if float(np.linalg.norm(ep)) < tol and float(np.linalg.norm(eo)) < 1e-3:
                break
            err = np.concatenate([ep, 0.6 * eo])
            J = self.compute_leg_jacobian(side, q_leg)
            dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
            q_leg = np.clip(q_leg + dq, q_lo, q_hi)
        p_final, _ = self.leg_fk(side, q_leg)
        return q_leg, float(np.linalg.norm(target_pos - p_final))

    def solve_arm_ik(
        self,
        side: str,
        target_pos: np.ndarray,
        q_init: np.ndarray | None = None,
        waist_yaw: float = 0.0,
        waist_pitch: float = 0.0,
        target_rot: np.ndarray | None = None,
        max_iter: int = 180,
        tol: float = 1e-5,
        damping: float = 1e-2,
    ) -> tuple[np.ndarray, float]:
        """Two-stage damped least-squares IK for a 6-DoF arm returning (q_arm, pos_error_m)."""
        idx = self.arm_indices[side]
        q_arm = (self.default_q[idx] if q_init is None else q_init[idx]).copy()
        q_lo, q_hi = self.q_min[idx], self.q_max[idx]

        # Stage 1: Reach target position cleanly with bounded step size
        pos_iters = max_iter // 2 if target_rot is not None else max_iter
        for _ in range(pos_iters):
            p_cur, _ = self.arm_fk(side, q_arm, waist_yaw=waist_yaw, waist_pitch=waist_pitch)
            ep = target_pos - p_cur
            if float(np.linalg.norm(ep)) < tol:
                break
            J = self.compute_hand_jacobian(side, q_arm, waist_yaw=waist_yaw, waist_pitch=waist_pitch)[:3, :]
            dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(3), ep)
            dq = np.clip(dq, -0.15, 0.15)
            q_arm = np.clip(q_arm + dq, q_lo, q_hi)

        # Stage 2: Refine full 6D pose when orientation is specified
        if target_rot is not None:
            for _ in range(max_iter):
                p_cur, R_cur = self.arm_fk(side, q_arm, waist_yaw=waist_yaw, waist_pitch=waist_pitch)
                ep = target_pos - p_cur
                eo = rotation_error_vec(R_cur, target_rot)
                if float(np.linalg.norm(ep)) < tol and float(np.linalg.norm(eo)) < 2e-3:
                    break
                err = np.concatenate([ep, 0.25 * eo])
                J = self.compute_hand_jacobian(side, q_arm, waist_yaw=waist_yaw, waist_pitch=waist_pitch)
                dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
                dq = np.clip(dq, -0.15, 0.15)
                q_arm = np.clip(q_arm + dq, q_lo, q_hi)

        p_final, _ = self.arm_fk(side, q_arm, waist_yaw=waist_yaw, waist_pitch=waist_pitch)
        return q_arm, float(np.linalg.norm(target_pos - p_final))
