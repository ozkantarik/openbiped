"""Egocentric depth camera for robot-mounted visual alignment.

The camera is anchored to a MuJoCo site on the robot (by default the
``head_camera_site``, or e.g. the ``right_hand_site`` when the hand itself is
the approaching sensor).  Depth is obtained by raycasting a pinhole grid of
rays with :func:`mujoco.mj_ray`, which runs headless and deterministically
without an OpenGL renderer.

Household chores use :meth:`locate_drawer_handle` to align the palm with the
drawer front flange from the robot's own viewpoint instead of relying solely
on ground-truth object poses.
"""

from __future__ import annotations

import mujoco
import numpy as np


class EgocentricDepthCamera:
    """Pinhole depth camera rigidly mounted on a robot site.

    Args:
        model: MuJoCo model containing the mount site.
        data: MuJoCo data holding the current pose (updated live by the sim).
        site_name: Site the camera is mounted on.
        forward_local: Optical axis expressed in the site frame.  The head
            site looks along local ``+X``; the hand site looks along local
            ``-Z`` (the finger direction when the palm points forward).
        width: Number of horizontal rays.
        height: Number of vertical rays.
        hfov_rad: Horizontal field of view in radians.
        vfov_rad: Vertical field of view in radians.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_name: str = "head_camera_site",
        forward_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
        width: int = 32,
        height: int = 24,
        hfov_rad: float = np.radians(70.0),
        vfov_rad: float = np.radians(50.0),
    ) -> None:
        self.model = model
        self.data = data
        self.site_name = site_name
        self._site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self._site_id < 0:
            raise KeyError(f"Camera mount site not found in MJCF: {site_name}")
        self._body_exclude = int(model.site_bodyid[self._site_id])
        fwd = np.asarray(forward_local, dtype=np.float64)
        self.forward_local = fwd / float(np.linalg.norm(fwd))
        self.width = int(width)
        self.height = int(height)
        self.hfov_rad = float(hfov_rad)
        self.vfov_rad = float(vfov_rad)
        self._geomgroup = np.ones(6, dtype=np.uint8)
        self._drawer_handle_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "drawer_handle"
        )

    def _frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (origin, forward, right, up) in world coordinates."""
        origin = self.data.site_xpos[self._site_id].copy()
        rot = self.data.site_xmat[self._site_id].reshape(3, 3)
        forward = rot @ self.forward_local
        forward = forward / float(np.linalg.norm(forward))
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(world_up, forward)
        norm = float(np.linalg.norm(right))
        # Looking straight up/down degenerates the basis: fall back to world +Y.
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64) if norm < 1e-6 else right / norm
        up = np.cross(forward, right)
        return origin, forward, right, up

    def ray_directions(self) -> np.ndarray:
        """Unit ray directions for the full pixel grid, shape (height, width, 3)."""
        _, forward, right, up = self._frame()
        tan_h = np.tan(0.5 * self.hfov_rad)
        tan_v = np.tan(0.5 * self.vfov_rad)
        xs = np.linspace(-tan_h, tan_h, self.width)
        ys = np.linspace(tan_v, -tan_v, self.height)
        dirs = (
            forward[None, None, :]
            + xs[None, :, None] * right[None, None, :]
            + ys[:, None, None] * up[None, None, :]
        )
        return dirs / np.linalg.norm(dirs, axis=2, keepdims=True)

    def capture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cast the ray grid.

        Returns:
            depth: ``(height, width)`` distances in meters (``inf`` on a miss).
            points: ``(height, width, 3)`` world hit points (NaN on a miss).
            geom_ids: ``(height, width)`` hit geom ids (-1 on a miss).
        """
        origin, _, _, _ = self._frame()
        dirs = self.ray_directions()
        depth = np.full((self.height, self.width), np.inf, dtype=np.float64)
        points = np.full((self.height, self.width, 3), np.nan, dtype=np.float64)
        geom_ids = np.full((self.height, self.width), -1, dtype=np.int32)
        geomid = np.zeros(1, dtype=np.int32)
        for row in range(self.height):
            for col in range(self.width):
                direction = dirs[row, col]
                dist = float(
                    mujoco.mj_ray(
                        self.model,
                        self.data,
                        origin,
                        direction,
                        self._geomgroup,
                        True,
                        self._body_exclude,
                        geomid,
                        None,
                    )
                )
                if dist >= 0.0:
                    depth[row, col] = dist
                    points[row, col] = origin + direction * dist
                    geom_ids[row, col] = int(geomid[0])
        return depth, points, geom_ids

    def depth_image(self) -> np.ndarray:
        """Depth image only, shape (height, width); ``inf`` where no surface was hit."""
        depth, _, _ = self.capture()
        return depth

    def locate_drawer_handle(self) -> np.ndarray | None:
        """Estimate the world position of the drawer front flange from depth hits.

        Returns the median hit point on the ``drawer_handle`` geom, or ``None``
        when fewer than three rays hit the flange (target out of view).
        """
        if self._drawer_handle_gid < 0:
            return None
        _, points, geom_ids = self.capture()
        hits = points[geom_ids == self._drawer_handle_gid]
        hits = hits[np.all(np.isfinite(hits), axis=1)] if hits.size else hits
        if len(hits) < 3:
            return None
        return np.median(hits, axis=0)
