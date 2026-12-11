"""CPU-native MuJoCo egocentric depth camera (mj_multiRay) + optional RGB renderer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class DepthFrame:
    """Single depth camera capture in head-camera local coordinates."""

    height: int
    width: int
    fovy_deg: float
    depth_m: np.ndarray        # (H, W) range along camera look ray (<= 0 means miss)
    geom_ids: np.ndarray       # (H, W) hit MuJoCo geom id (-1 on miss)
    points_cam: np.ndarray     # (N_hits, 3) points in site/head frame (+X forward, +Y left, +Z up)
    hit_geom_ids: np.ndarray   # (N_hits,) hit geom ids


class EgocentricDepthCamera:
    """64x48 pinhole depth camera executed via MuJoCo mj_multiRay on CPU (~0.15 ms/frame)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "head_camera_site",
        head_body_name: str = "head_link",
        width: int = 64,
        height: int = 48,
        fovy_deg: float = 58.0,
        cutoff_m: float = 6.0,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.width = width
        self.height = height
        self.nray = width * height
        self.fovy_deg = fovy_deg
        self.cutoff_m = cutoff_m
        self.rng = np.random.default_rng(seed)

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Camera site '{site_name}' not found in MJCF model")
        self.head_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, head_body_name)

        # Precompute unit ray directions in head_camera_site frame (+X forward, +Y left, +Z up)
        fy = 0.5 * height / math.tan(math.radians(0.5 * fovy_deg))
        fx = fy
        cx = 0.5 * (width - 1)
        cy = 0.5 * (height - 1)
        u_grid, v_grid = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        # Image u right -> -Y in robot head frame; Image v down -> -Z in robot head frame
        ray_x = np.ones_like(u_grid)
        ray_y = -(u_grid - cx) / fx
        ray_z = -(v_grid - cy) / fy
        dirs = np.stack([ray_x, ray_y, ray_z], axis=-1).reshape(-1, 3)
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        self._local_dirs = np.ascontiguousarray(dirs / norms, dtype=np.float64)

        self._geomid_buf = np.empty(self.nray, dtype=np.int32)
        self._dist_buf = np.empty(self.nray, dtype=np.float64)

    def capture(self, data: mujoco.MjData, add_noise: bool = True) -> DepthFrame:
        """Cast mj_multiRay from head_camera_site and return depth frame + noisy 3D point cloud."""
        pnt = np.ascontiguousarray(data.site_xpos[self.site_id], dtype=np.float64)
        rot_wc = data.site_xmat[self.site_id].reshape(3, 3)
        world_dirs = np.ascontiguousarray((self._local_dirs @ rot_wc.T).reshape(-1), dtype=np.float64)

        mujoco.mj_multiRay(
            self.model,
            data,
            pnt,
            world_dirs,
            None,
            True,
            int(self.head_body_id),
            self._geomid_buf,
            self._dist_buf,
            None,
            self.nray,
            float(self.cutoff_m),
        )

        dists = self._dist_buf.copy()
        gids = self._geomid_buf.copy()
        valid = (gids >= 0) & (dists > 0.05) & (dists < self.cutoff_m)

        if add_noise and np.any(valid):
            sigma = 0.0025 * (dists[valid] ** 2)
            dists[valid] = np.clip(dists[valid] + self.rng.normal(0.0, sigma), 0.05, self.cutoff_m)
            # Subtle 1.5% ToF dropout
            drop = self.rng.random(int(np.sum(valid))) < 0.015
            if np.any(drop):
                valid_idx = np.flatnonzero(valid)[drop]
                valid[valid_idx] = False
                dists[valid_idx] = -1.0
                gids[valid_idx] = -1

        points_local = self._local_dirs[valid] * dists[valid, None]
        return DepthFrame(
            height=self.height,
            width=self.width,
            fovy_deg=self.fovy_deg,
            depth_m=dists.reshape(self.height, self.width),
            geom_ids=gids.reshape(self.height, self.width),
            points_cam=points_local,
            hit_geom_ids=gids[valid],
        )

    def render_rgb_optional(self, data: mujoco.MjData, camera_name: str = "head_rgbd") -> np.ndarray | None:
        """Try OpenGL RGB render when display/OSMesa/EGL exists; return None gracefully on headless CPU."""
        try:
            renderer = mujoco.Renderer(self.model, height=self.height * 2, width=self.width * 2)
            try:
                renderer.update_scene(data, camera=camera_name)
                return renderer.render().copy()
            finally:
                renderer.close()
        except Exception:
            return None
