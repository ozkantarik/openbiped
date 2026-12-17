"""Pure-NumPy watertight manifold triangle mesh primitives & binary STL exporter."""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAFE_HOME_BED_MM = (210.0, 210.0, 205.0)
ENDER_PRUSA_BED_MM = (220.0, 220.0, 220.0)


@dataclass
class MeshAudit:
    """Geometric & 3D-printability verification metrics for one STL mesh."""

    path: str
    triangle_count: int
    vertex_count: int
    connected_components: int
    watertight: bool
    nonmanifold_edges: int
    boundary_edges: int
    volume_cm3: float
    bbox_min_mm: list[float]
    bbox_max_mm: list[float]
    bbox_size_mm: list[float]
    fits_home_printer_220mm: bool
    fits_safe_envelope_210mm: bool


def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    c1 = _cross2(a, b, p)
    c2 = _cross2(b, c, p)
    c3 = _cross2(c, a, p)
    return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9


def _signed_area_2d(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_poly_2d(px: float, py: float, poly: np.ndarray) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
    return inside


def _triangulate_polygon_with_holes(
    outer_ccw: np.ndarray,
    holes: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[tuple[int, int]], list[list[int]]]:
    """Triangulate a 2D CCW outer polygon with 0+ holes via conformal boundary-refined Delaunay."""
    from scipy.spatial import Delaunay

    outer = np.asarray(outer_ccw, dtype=np.float64)
    if _signed_area_2d(outer) < 0:
        outer = outer[::-1].copy()
    hole_polys: list[np.ndarray] = []
    for h in holes or []:
        ha = np.asarray(h, dtype=np.float64)
        if _signed_area_2d(ha) > 0:
            ha = ha[::-1].copy()
        hole_polys.append(ha)

    loops: list[np.ndarray] = [outer] + hole_polys

    # Refine any boundary segment not directly present in the Delaunay graph until all segments conform
    tri: Delaunay | None = None
    all_pts = np.zeros((0, 2), dtype=np.float64)
    boundary_edges: list[tuple[int, int]] = []
    for _pass in range(8):
        pts_list: list[np.ndarray] = []
        edges: list[tuple[int, int]] = []
        off = 0
        for lp in loops:
            nl = len(lp)
            pts_list.append(lp)
            for i in range(nl):
                edges.append((off + i, off + ((i + 1) % nl)))
            off += nl
        all_pts = np.vstack(pts_list)
        boundary_edges = edges
        tri = Delaunay(all_pts)
        del_edges: set[tuple[int, int]] = set()
        for a, b, c in tri.simplices:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                del_edges.add((min(u, v), max(u, v)))

        missing = False
        new_loops: list[np.ndarray] = []
        off = 0
        for lp in loops:
            nl = len(lp)
            refined: list[np.ndarray] = []
            for i in range(nl):
                p0 = lp[i]
                p1 = lp[(i + 1) % nl]
                u, v = off + i, off + ((i + 1) % nl)
                refined.append(p0)
                if (min(u, v), max(u, v)) not in del_edges:
                    refined.append(0.5 * (p0 + p1))
                    missing = True
            off += nl
            new_loops.append(np.asarray(refined, dtype=np.float64))
        loops = new_loops
        if not missing:
            break

    assert tri is not None
    tris: list[list[int]] = []
    for simp in tri.simplices:
        ia, ib, ic = int(simp[0]), int(simp[1]), int(simp[2])
        a, b, c = all_pts[ia], all_pts[ib], all_pts[ic]
        area2 = _cross2(a, b, c)
        if abs(area2) <= 1e-10:
            continue
        cent = (a + b + c) / 3.0
        cx, cy = float(cent[0]), float(cent[1])
        if not _point_in_poly_2d(cx, cy, loops[0]):
            continue
        if any(_point_in_poly_2d(cx, cy, hp) for hp in loops[1:]):
            continue
        if area2 < 0:
            tris.append([ia, ic, ib])
        else:
            tris.append([ia, ib, ic])
    return all_pts, boundary_edges, tris


class TriangleMesh:
    """Watertight solid triangle mesh with transform & binary STL IO."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        self.vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)

    def copy(self) -> TriangleMesh:
        return TriangleMesh(self.vertices.copy(), self.faces.copy())

    def translate(self, xyz_mm: Iterable[float]) -> TriangleMesh:
        t = np.asarray(list(xyz_mm), dtype=np.float64).reshape(1, 3)
        return TriangleMesh(self.vertices + t, self.faces.copy())

    def rotate_euler_deg(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> TriangleMesh:
        ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
        Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
        Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
        Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rx
        return TriangleMesh(self.vertices @ R.T, self.faces.copy())

    def mirror_y(self) -> TriangleMesh:
        v = self.vertices.copy()
        v[:, 1] *= -1.0
        # Reflection flips triangle winding
        f = self.faces[:, [0, 2, 1]].copy()
        return TriangleMesh(v, f)

    def align_on_bed(self) -> TriangleMesh:
        """Shift XY center to (0, 0) and rest minimum Z cleanly on z = 0 print bed."""
        mn = self.vertices.min(axis=0)
        mx = self.vertices.max(axis=0)
        shift = np.array([-0.5 * (mn[0] + mx[0]), -0.5 * (mn[1] + mx[1]), -mn[2]], dtype=np.float64)
        return TriangleMesh(self.vertices + shift, self.faces.copy())

    def signed_volume_cm3(self) -> float:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        vol_mm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        return vol_mm3 / 1000.0

    def check_manifold(self) -> tuple[bool, int, int]:
        """Return (is_watertight, nonmanifold_edges, boundary_edges)."""
        from collections import Counter

        dir_counts: Counter[tuple[int, int]] = Counter()
        undir_counts: Counter[tuple[int, int]] = Counter()
        for f in self.faces:
            a, b, c = int(f[0]), int(f[1]), int(f[2])
            for u, v in ((a, b), (b, c), (c, a)):
                dir_counts[(u, v)] += 1
                undir_counts[(min(u, v), max(u, v))] += 1

        boundary = sum(1 for _, cnt in undir_counts.items() if cnt == 1)
        nonmanifold = sum(1 for _, cnt in undir_counts.items() if cnt != 2)
        orient_mismatch = sum(1 for (u, v), cnt in dir_counts.items() if cnt != 1 or dir_counts[(v, u)] != 1)
        ok = boundary == 0 and nonmanifold == 0 and orient_mismatch == 0 and len(self.faces) > 0
        return ok, nonmanifold + orient_mismatch, boundary

    def to_binary_stl(self, path: Path, header_label: str = "OpenBiped Parametric CAD") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        normals = normals / norms

        hdr = header_label.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
        with path.open("wb") as f:
            f.write(hdr)
            f.write(struct.pack("<I", len(self.faces)))
            # Vectorized binary STL pack (<12fH = 50 bytes per triangle)
            buf = bytearray(50 * len(self.faces))
            for idx in range(len(self.faces)):
                struct.pack_into(
                    "<12fH",
                    buf,
                    idx * 50,
                    float(normals[idx, 0]),
                    float(normals[idx, 1]),
                    float(normals[idx, 2]),
                    float(v0[idx, 0]),
                    float(v0[idx, 1]),
                    float(v0[idx, 2]),
                    float(v1[idx, 0]),
                    float(v1[idx, 1]),
                    float(v1[idx, 2]),
                    float(v2[idx, 0]),
                    float(v2[idx, 1]),
                    float(v2[idx, 2]),
                    0,
                )
            f.write(buf)
        return path

    @classmethod
    def box(cls, sx: float, sy: float, sz: float, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> TriangleMesh:
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        cx, cy, cz = center
        v = np.array(
            [
                [cx - hx, cy - hy, cz - hz],
                [cx + hx, cy - hy, cz - hz],
                [cx + hx, cy + hy, cz - hz],
                [cx - hx, cy + hy, cz - hz],
                [cx - hx, cy - hy, cz + hz],
                [cx + hx, cy - hy, cz + hz],
                [cx + hx, cy + hy, cz + hz],
                [cx - hx, cy + hy, cz + hz],
            ],
            dtype=np.float64,
        )
        f = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [2, 3, 7],
                [2, 7, 6],
                [1, 2, 6],
                [1, 6, 5],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int64,
        )
        return cls(v, f)

    @classmethod
    def cylinder(cls, radius: float, height: float, segments: int = 36, z0: float = 0.0) -> TriangleMesh:
        ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        outer = np.column_stack([radius * np.cos(ang), radius * np.sin(ang)])
        return cls.extrude(outer, z0=z0, z1=z0 + height, holes=None)

    @classmethod
    def hollow_cylinder(cls, r_inner: float, r_outer: float, height: float, segments: int = 36, z0: float = 0.0) -> TriangleMesh:
        ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
        outer = np.column_stack([r_outer * np.cos(ang), r_outer * np.sin(ang)])
        hole = np.column_stack([r_inner * np.cos(ang), r_inner * np.sin(ang)])
        return cls.extrude(outer, z0=z0, z1=z0 + height, holes=[hole])

    @classmethod
    def extrude(
        cls,
        outer_ccw: np.ndarray,
        z0: float,
        z1: float,
        holes: list[np.ndarray] | None = None,
    ) -> TriangleMesh:
        """Extrude a 2D polygon with optional interior holes into a strictly watertight 3D solid."""
        pts_2d, boundary_edges, tris_2d = _triangulate_polygon_with_holes(outer_ccw, holes)
        n = len(pts_2d)
        v_bot = np.column_stack([pts_2d, np.full(n, float(z0))])
        v_top = np.column_stack([pts_2d, np.full(n, float(z1))])
        verts = np.vstack([v_bot, v_top])

        faces: list[list[int]] = []
        # Bottom cap (outward normal -Z -> reverse CCW top order)
        for a, b, c in tris_2d:
            faces.append([a, c, b])
        # Top cap (outward normal +Z -> CCW)
        for a, b, c in tris_2d:
            faces.append([n + a, n + b, n + c])
        # Side walls along all boundary edges (outer + inner holes)
        for u, v in boundary_edges:
            faces.append([u, v, n + v])
            faces.append([u, n + v, n + u])
        return cls(verts, np.asarray(faces, dtype=np.int64))

    @classmethod
    def extrude_regions(
        cls,
        outer_ccw: np.ndarray,
        sub_regions: list[tuple[np.ndarray, float]],
        default_z: float,
        z0: float = 0.0,
    ) -> TriangleMesh:
        """Build a SINGLE connected 1-component watertight multi-step manifold solid.

        ``outer_ccw`` defines the footprint; ``default_z`` sets base extrusion height above ``z0``.
        Each ``(poly, height)`` in ``sub_regions`` overrides the top Z height inside ``poly`` in order
        (use ``height <= z0`` for thru-holes/voids, ``z0 < height < default_z`` for pockets/trays,
        and ``height > default_z`` for raised bosses/walls/rabbets).
        """
        from scipy.spatial import Delaunay

        outer = np.asarray(outer_ccw, dtype=np.float64)
        if _signed_area_2d(outer) < 0:
            outer = outer[::-1].copy()
        polys: list[np.ndarray] = [outer]
        heights: list[float] = [float(default_z)]
        for reg_poly, reg_h in sub_regions:
            arr = np.asarray(reg_poly, dtype=np.float64)
            if _signed_area_2d(arr) < 0:
                arr = arr[::-1].copy()
            polys.append(arr)
            heights.append(float(reg_h))

        # Unified conformal Delaunay edge refinement across all region boundaries together
        loops = [p.copy() for p in polys]
        tri: Delaunay | None = None
        all_pts = np.zeros((0, 2), dtype=np.float64)
        for _pass in range(8):
            pts_list: list[np.ndarray] = []
            off = 0
            for lp in loops:
                pts_list.append(lp)
                off += len(lp)
            all_pts = np.vstack(pts_list)
            tri = Delaunay(all_pts)
            del_edges: set[tuple[int, int]] = set()
            for a, b, c in tri.simplices:
                for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                    del_edges.add((min(u, v), max(u, v)))

            missing = False
            new_loops: list[np.ndarray] = []
            off = 0
            for lp in loops:
                nl = len(lp)
                refined: list[np.ndarray] = []
                for i in range(nl):
                    p0 = lp[i]
                    p1 = lp[(i + 1) % nl]
                    u, v = off + i, off + ((i + 1) % nl)
                    refined.append(p0)
                    if (min(u, v), max(u, v)) not in del_edges:
                        refined.append(0.5 * (p0 + p1))
                        missing = True
                off += nl
                new_loops.append(np.asarray(refined, dtype=np.float64))
            loops = new_loops
            if not missing:
                break

        assert tri is not None
        active_tris: list[tuple[int, int, int, float]] = []
        he_height: dict[tuple[int, int], float] = {}
        z_set: set[float] = {round(float(z0), 5)}
        for simp in tri.simplices:
            ia, ib, ic = int(simp[0]), int(simp[1]), int(simp[2])
            a, b, c = all_pts[ia], all_pts[ib], all_pts[ic]
            area2 = _cross2(a, b, c)
            if abs(area2) <= 1e-10:
                continue
            cx = float((a[0] + b[0] + c[0]) / 3.0)
            cy = float((a[1] + b[1] + c[1]) / 3.0)
            if not _point_in_poly_2d(cx, cy, loops[0]):
                continue
            h_tri = heights[0]
            for idx in range(1, len(loops)):
                if _point_in_poly_2d(cx, cy, loops[idx]):
                    h_tri = heights[idx]
            if h_tri <= z0 + 1e-7:
                continue
            h_q = round(h_tri, 5)
            z_set.add(h_q)
            if area2 < 0:
                ib, ic = ic, ib
            active_tris.append((ia, ib, ic, h_q))
            for u, v in ((ia, ib), (ib, ic), (ic, ia)):
                he_height[(u, v)] = h_q

        z_levels = sorted(z_set)
        z0_q = round(float(z0), 5)
        vert_map: dict[tuple[int, int, int], int] = {}
        verts: list[tuple[float, float, float]] = []

        def _vid(pt_idx: int, z_val: float) -> int:
            x, y = float(all_pts[pt_idx, 0]), float(all_pts[pt_idx, 1])
            key = (round(x * 1e4), round(y * 1e4), round(z_val * 1e5))
            vi = vert_map.get(key)
            if vi is None:
                vi = len(verts)
                vert_map[key] = vi
                verts.append((x, y, float(z_val)))
            return vi

        faces: list[list[int]] = []
        for ia, ib, ic, h_q in active_tris:
            # Bottom cap (normal -Z)
            faces.append([_vid(ia, z0_q), _vid(ic, z0_q), _vid(ib, z0_q)])
            # Top cap at region height h_q (normal +Z)
            faces.append([_vid(ia, h_q), _vid(ib, h_q), _vid(ic, h_q)])

        # Vertical walls sliced cleanly across intermediate global Z-levels -> zero T-junctions
        for (u, v), h1 in he_height.items():
            h2 = he_height.get((v, u), z0_q)
            if h1 <= h2 + 1e-7:
                continue
            span = [zv for zv in z_levels if h2 - 1e-7 <= zv <= h1 + 1e-7]
            for k in range(len(span) - 1):
                z_lo, z_hi = span[k], span[k + 1]
                u_lo, v_lo = _vid(u, z_lo), _vid(v, z_lo)
                u_hi, v_hi = _vid(u, z_hi), _vid(v, z_hi)
                faces.append([u_lo, v_lo, v_hi])
                faces.append([u_lo, v_hi, u_hi])

        return cls(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64))

    @classmethod
    def extrude_stepped(
        cls,
        base_outer: np.ndarray,
        base_z0: float,
        base_z1: float,
        island_outer: np.ndarray,
        island_z2: float,
        base_holes: list[np.ndarray] | None = None,
        island_holes: list[np.ndarray] | None = None,
    ) -> TriangleMesh:
        """Build a SINGLE connected 1-component watertight stepped manifold solid."""
        sub: list[tuple[np.ndarray, float]] = [(island_outer, float(island_z2))]
        for h in base_holes or []:
            sub.append((h, float(base_z0)))
        for h in island_holes or []:
            sub.append((h, float(base_z0)))
        return cls.extrude_regions(base_outer, sub, default_z=float(base_z1), z0=float(base_z0))


def circle_2d(cx: float, cy: float, radius: float, segments: int = 24) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    return np.column_stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)])


def rounded_rect_2d(sx: float, sy: float, r: float = 4.0, cx: float = 0.0, cy: float = 0.0, arc_pts: int = 6) -> np.ndarray:
    r = min(r, 0.45 * min(sx, sy))
    hx, hy = 0.5 * sx - r, 0.5 * sy - r
    corners = [(hx, hy, 0.0), (-hx, hy, 0.5 * math.pi), (-hx, -hy, math.pi), (hx, -hy, 1.5 * math.pi)]
    pts: list[tuple[float, float]] = []
    for ox, oy, a0 in corners:
        for k in range(arc_pts):
            a = a0 + (0.5 * math.pi) * k / arc_pts
            pts.append((cx + ox + r * math.cos(a), cy + oy + r * math.sin(a)))
    return np.asarray(pts, dtype=np.float64)


def compose_meshes(parts: Iterable[TriangleMesh]) -> TriangleMesh:
    """Combine multiple disjoint watertight solid shells into a single multi-body TriangleMesh."""
    verts_all: list[np.ndarray] = []
    faces_all: list[np.ndarray] = []
    v_offset = 0
    for part in parts:
        verts_all.append(part.vertices)
        faces_all.append(part.faces + v_offset)
        v_offset += len(part.vertices)
    if not verts_all:
        return TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    return TriangleMesh(np.vstack(verts_all), np.vstack(faces_all))


def audit_stl_file(path: Path) -> MeshAudit:
    """Read binary STL and verify watertight manifold topology, enclosed volume & home 3D printer envelope."""
    from collections import Counter

    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL too small: {path}")
    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_len = 84 + tri_count * 50
    if len(raw) != expected_len:
        raise ValueError(f"Invalid binary STL byte length ({len(raw)} != {expected_len}) for {path}")

    # Deduplicate quantized vertex coordinates (1e-4 mm) to verify edge topology directly from serialized STL
    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for i in range(tri_count):
        vals = struct.unpack_from("<12fH", raw, 84 + i * 50)
        tri_idx: list[int] = []
        for k in range(3):
            x, y, z = vals[3 + 3 * k], vals[4 + 3 * k], vals[5 + 3 * k]
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"Non-finite vertex in {path}")
            key = (int(round(x * 1e4)), int(round(y * 1e4)), int(round(z * 1e4)))
            vi = vert_map.get(key)
            if vi is None:
                vi = len(verts)
                vert_map[key] = vi
                verts.append((x, y, z))
            tri_idx.append(vi)
        faces.append((tri_idx[0], tri_idx[1], tri_idx[2]))

    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    dir_counts: Counter[tuple[int, int]] = Counter()
    undir_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            dir_counts[(u, v)] += 1
            undir_counts[(min(u, v), max(u, v))] += 1

    boundary = sum(1 for cnt in undir_counts.values() if cnt == 1)
    nonmanifold = sum(1 for cnt in undir_counts.values() if cnt != 2)
    orient_err = sum(1 for (u, v), cnt in dir_counts.items() if cnt != 1 or dir_counts[(v, u)] != 1)

    # Count connected vertex components via BFS
    adj: list[list[int]] = [[] for _ in range(len(v_arr))]
    for a, b, c in faces:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    seen = [False] * len(v_arr)
    comps = 0
    for start in range(len(v_arr)):
        if seen[start]:
            continue
        comps += 1
        q = [start]
        seen[start] = True
        while q:
            cur = q.pop()
            for nb in adj[cur]:
                if not seen[nb]:
                    seen[nb] = True
                    q.append(nb)

    v0, v1, v2 = v_arr[f_arr[:, 0]], v_arr[f_arr[:, 1]], v_arr[f_arr[:, 2]]
    vol_cm3 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0) / 1000.0
    mn = v_arr.min(axis=0)
    mx = v_arr.max(axis=0)
    sz = mx - mn
    fits_safe = bool(sz[0] <= SAFE_HOME_BED_MM[0] and sz[1] <= SAFE_HOME_BED_MM[1] and sz[2] <= SAFE_HOME_BED_MM[2])
    fits_220 = bool(sz[0] <= ENDER_PRUSA_BED_MM[0] and sz[1] <= ENDER_PRUSA_BED_MM[1] and sz[2] <= ENDER_PRUSA_BED_MM[2])
    return MeshAudit(
        path=str(path),
        triangle_count=tri_count,
        vertex_count=len(v_arr),
        connected_components=comps,
        watertight=(comps == 1 and boundary == 0 and nonmanifold == 0 and orient_err == 0 and vol_cm3 > 0.0),
        nonmanifold_edges=nonmanifold + orient_err,
        boundary_edges=boundary,
        volume_cm3=round(vol_cm3, 3),
        bbox_min_mm=[round(float(x), 2) for x in mn],
        bbox_max_mm=[round(float(x), 2) for x in mx],
        bbox_size_mm=[round(float(x), 2) for x in sz],
        fits_home_printer_220mm=fits_220,
        fits_safe_envelope_210mm=fits_safe,
    )
