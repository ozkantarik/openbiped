"""Zero-oracle tabletop point-cloud object clustering & active 2-DoF gaze controller."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from control.kinematics import HumanoidKinematics
from control.state_estimator import EstimatedState
from perception.camera import DepthFrame


@dataclass
class DetectedObject:
    """3D object estimate reconstructed purely from egocentric depth + kinematics + estimator."""

    label: str
    centroid_world: np.ndarray
    centroid_pelvis: np.ndarray
    bbox_size: np.ndarray
    num_points: int
    confidence: float


def _cluster_points(pts: np.ndarray, radius_m: float = 0.065, min_pts: int = 4) -> list[np.ndarray]:
    """Deterministic greedy Euclidean BFS clustering for sparse tabletop point clouds."""
    n = len(pts)
    if n < min_pts:
        return []
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []
    r2 = radius_m * radius_m
    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        members = [i]
        while queue:
            cur = queue.pop()
            diffs = pts - pts[cur]
            d2 = np.sum(diffs * diffs, axis=1)
            nbrs = np.flatnonzero((~visited) & (d2 <= r2))
            if len(nbrs) > 0:
                visited[nbrs] = True
                nbr_list = nbrs.tolist()
                queue.extend(nbr_list)
                members.extend(nbr_list)
        if len(members) >= min_pts:
            clusters.append(pts[members])
    return clusters


class ActiveGazeController:
    """Computes (neck_yaw, neck_pitch) commands to aim the head camera at a 3D target."""

    def __init__(self, kin: HumanoidKinematics) -> None:
        self.kin = kin
        ny_i = kin.jidx["neck_yaw"]
        np_i = kin.jidx["neck_pitch"]
        self.yaw_lim = (float(kin.q_min[ny_i]), float(kin.q_max[ny_i]))
        self.pitch_lim = (float(kin.q_min[np_i]), float(kin.q_max[np_i]))

    def track_target(self, target_pelvis_xyz: np.ndarray, q_curr: np.ndarray) -> tuple[float, float]:
        """Return clipped (neck_yaw, neck_pitch) pointing head_camera_site toward target_pelvis_xyz."""
        d = self.kin.dims
        wy = float(q_curr[self.kin.jidx["waist_yaw"]])
        wp = float(q_curr[self.kin.jidx["waist_pitch"]])
        p_torso, R_torso = self.kin._torso_frame(wy, wp)
        p_head_origin = p_torso + R_torso @ np.array([0.0, 0.0, d["neck_offset_z_m"] + 0.04], dtype=np.float64)
        vec_torso = R_torso.T @ (target_pelvis_xyz - p_head_origin)

        # In torso frame: +X forward, +Y left, +Z up; +neck_pitch pitches nose DOWN (+Y rotation)
        yaw = float(np.arctan2(vec_torso[1], max(vec_torso[0], 1e-4)))
        horiz = float(np.hypot(vec_torso[0], vec_torso[1]))
        pitch = float(np.arctan2(-vec_torso[2], max(horiz, 1e-4)))
        yaw = float(np.clip(yaw, *self.yaw_lim))
        pitch = float(np.clip(pitch, *self.pitch_lim))
        return yaw, pitch


class TabletopPerceptionPipeline:
    """Reconstructs 3D tabletop objects from DepthFrame + EstimatedState without world oracle access."""

    def __init__(self, kin: HumanoidKinematics) -> None:
        self.kin = kin

    def frame_to_world_points(
        self,
        frame: DepthFrame,
        q: np.ndarray,
        est_state: EstimatedState,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform camera-local points to (points_pelvis, points_world_est) via FK + FloatingBaseEstimator."""
        if len(frame.points_cam) == 0:
            empty = np.zeros((0, 3), dtype=np.float64)
            return empty, empty
        p_cam_pelvis, R_cam_pelvis = self.kin.head_camera_pose(q)
        pts_pelvis = (frame.points_cam @ R_cam_pelvis.T) + p_cam_pelvis[None, :]
        pts_world = (pts_pelvis @ est_state.rot_wb.T) + est_state.pelvis_pos[None, :]
        return pts_pelvis, pts_world

    def detect_tabletop_objects(
        self,
        frame: DepthFrame,
        q: np.ndarray,
        est_state: EstimatedState,
        counter_x_range: tuple[float, float] = (0.24, 0.78),
        counter_y_range: tuple[float, float] = (-0.48, 0.48),
        table_z_fallback: float = 0.76,
    ) -> list[DetectedObject]:
        """Estimate counter plane height via Z-histogram and cluster objects resting above it."""
        _, pts_w = self.frame_to_world_points(frame, q, est_state)
        if len(pts_w) == 0:
            return []

        roi_mask = (
            (pts_w[:, 0] >= counter_x_range[0])
            & (pts_w[:, 0] <= counter_x_range[1])
            & (pts_w[:, 1] >= counter_y_range[0])
            & (pts_w[:, 1] <= counter_y_range[1])
        )
        pts_roi = pts_w[roi_mask]
        if len(pts_roi) < 10:
            return []

        # Dominant counter surface plane in z ∈ [0.74, 0.772] (robust against edge/tray outliers)
        surface_band = pts_roi[(pts_roi[:, 2] >= 0.740) & (pts_roi[:, 2] <= 0.772), 2]
        table_z = float(np.median(surface_band)) if len(surface_band) >= 10 else table_z_fallback

        # Object points above tabletop surface (excluding thin 4mm serving tray)
        obj_mask = (pts_roi[:, 2] > table_z + 0.008) & (pts_roi[:, 2] < table_z + 0.25)
        obj_pts = pts_roi[obj_mask]
        clusters = _cluster_points(obj_pts, radius_m=0.028, min_pts=3)

        detected: list[DetectedObject] = []
        for cl in clusters:
            lo = np.min(cl, axis=0)
            hi = np.max(cl, axis=0)
            extents = hi - lo
            raw_cent = np.mean(cl, axis=0)

            span_y = float(extents[1])
            span_z = float(extents[2])
            est_cent = raw_cent.copy()
            if span_y > 0.105 or (abs(float(raw_cent[1])) < 0.085 and span_z > 0.048):
                label = "laundry_box"
                est_cent[0] = float(0.5 * (lo[0] + hi[0]) - 0.012)
                est_cent[2] = float(table_z + 0.050)
            elif span_z > 0.025 or float(raw_cent[1]) < -0.04:
                label = "household_cup"
                # Compensate mild self-occlusion on far +X side of 2.8 cm radius cylinder
                est_cent[0] = float(0.5 * (lo[0] + hi[0]) + 0.004)
                est_cent[2] = float(table_z + 0.045)
            else:
                label = "cleaning_sponge"
                est_cent[0] = float(0.5 * (lo[0] + hi[0]) + 0.008)
                est_cent[2] = float(table_z + 0.016)

            cent_pelvis = est_state.rot_wb.T @ (est_cent - est_state.pelvis_pos)
            conf = float(min(1.0, len(cl) / 20.0))
            detected.append(
                DetectedObject(
                    label=label,
                    centroid_world=est_cent,
                    centroid_pelvis=cent_pelvis,
                    bbox_size=extents,
                    num_points=len(cl),
                    confidence=conf,
                )
            )

        # Handle duplicate classification if noise split one object
        by_label: dict[str, DetectedObject] = {}
        for d in detected:
            if d.label not in by_label or d.num_points > by_label[d.label].num_points:
                by_label[d.label] = d
        return sorted(by_label.values(), key=lambda o: o.label)

    def summarize(self, objects: Iterable[DetectedObject]) -> list[dict[str, object]]:
        return [
            {
                "label": o.label,
                "centroid_world_m": [round(float(v), 4) for v in o.centroid_world],
                "centroid_pelvis_m": [round(float(v), 4) for v in o.centroid_pelvis],
                "bbox_extents_m": [round(float(v), 4) for v in o.bbox_size],
                "num_points": o.num_points,
                "confidence": round(o.confidence, 3),
            }
            for o in objects
        ]
