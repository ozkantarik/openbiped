"""Render compact dark-theme 3D animated GIFs from real exported MuJoCo replay JSONs for README showcase."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def _draw_replay_gif(replay_path: Path, out_gif: Path, title: str, max_frames: int = 56, fps: int = 12) -> Path:
    rep = json.loads(replay_path.read_text(encoding="utf-8"))
    geoms = rep["schema"]["geoms"]
    frames = rep["frames"]
    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in idx]

    fig = plt.figure(figsize=(6.4, 4.4), dpi=100, facecolor="#080d16")
    ax = fig.add_subplot(111, projection="3d", facecolor="#080d16")
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames: list[Image.Image] = []

    is_loco = "dcm_walk" in replay_path.stem or "standing" in replay_path.stem
    for f in frames:
        ax.cla()
        ax.set_facecolor("#080d16")
        ax.grid(False)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor("#0c1320")
            pane.set_edgecolor("#1e2d45")
        ax.tick_params(colors="#64748b", labelsize=7)

        com = f.get("com", [0.0, 0.0, 0.72])
        if is_loco:
            ax.set_xlim(com[0] - 0.85, com[0] + 0.85)
            ax.set_ylim(com[1] - 0.75, com[1] + 0.75)
            ax.set_zlim(0.0, 1.38)
            ax.view_init(elev=18, azim=-58)
        else:
            ax.set_xlim(-0.22, 0.72)
            ax.set_ylim(-0.56, 0.56)
            ax.set_zlim(0.0, 1.34)
            ax.view_init(elev=22, azim=-44)

        gpos = f["geom_pos"]
        gmat = f["geom_xmat"]
        # Draw floor grid hints
        gx = np.linspace(-0.3, 0.9, 7) if not is_loco else np.linspace(com[0] - 0.8, com[0] + 0.8, 7)
        for x0 in gx:
            ax.plot([x0, x0], [-0.6, 0.6], [0.0, 0.0], color="#152236", lw=0.6)

        for gi, g in enumerate(geoms):
            if g["type"] == "plane":
                continue
            name = g["name"]
            p = np.array(gpos[gi], dtype=np.float64)
            r = np.array(gmat[gi], dtype=np.float64).reshape(3, 3)
            rgba = g["rgba"]
            c = (float(rgba[0]), float(rgba[1]), float(rgba[2]), max(0.35, float(rgba[3])))
            sz = g["size"]
            if g["type"] in ("capsule", "cylinder"):
                half_l = float(sz[1]) if len(sz) > 1 else float(sz[0])
                axis = r @ np.array([0.0, 0.0, half_l])
                p0, p1 = p - axis, p + axis
                lw = max(1.8, min(9.5, float(sz[0]) * 145.0))
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=c, lw=lw, solid_capstyle="round")
            elif g["type"] == "sphere":
                ms = max(3.5, float(sz[0]) * 165.0)
                ax.scatter([p[0]], [p[1]], [p[2]], color=c, s=ms * ms * 0.45)
            else:
                # Box center marker + oriented frame edges for crisp scene readability
                pts = []
                for sx in (-sz[0], sz[0]):
                    for sy in (-sz[1], sz[1]):
                        for szz in (-sz[2], sz[2]):
                            pts.append(p + r @ np.array([sx, sy, szz]))
                pts_a = np.array(pts)
                edges = (
                    (0, 1), (2, 3), (4, 5), (6, 7),
                    (0, 2), (1, 3), (4, 6), (5, 7),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                )
                lw = 1.6 if any(k in name for k in ("garment", "iron", "cup", "sponge", "drawer", "utility", "handle")) else 0.9
                for i0, i1 in edges:
                    ax.plot(
                        [pts_a[i0, 0], pts_a[i1, 0]],
                        [pts_a[i0, 1], pts_a[i1, 1]],
                        [pts_a[i0, 2], pts_a[i1, 2]],
                        color=c[:3],
                        alpha=c[3],
                        lw=lw,
                    )

        # Ground CoM plumb line
        ax.plot([com[0], com[0]], [com[1], com[1]], [0.0, com[2]], color="#38bdf8", ls="--", lw=1.0, alpha=0.8)
        ax.scatter([com[0]], [com[1]], [0.01], color="#38bdf8", s=28)

        tilt = max(abs(f["rpy_deg"][0]), abs(f["rpy_deg"][1]))
        fig.suptitle(
            f"OpenBiped 500 Hz MuJoCo · {title}",
            color="#e2e8f0",
            fontsize=10.5,
            fontweight="bold",
            y=0.97,
        )
        ax.set_title(
            f"t = {f['t']:.2f} s  |  Pelvis Z = {f['pelvis_z']:.3f} m  |  Max Tilt = {tilt:.1f}°  |  GRF = {f['grf_l']:.0f} / {f['grf_r']:.0f} N",
            color="#7dd3fc",
            fontsize=8.2,
            pad=2,
        )
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        fig.canvas.draw()
        rgba_buf = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba_buf[:, :, :3]).quantize(colors=96, method=Image.Quantize.MEDIANCUT))

    plt.close(fig)
    dur_ms = int(round(1000.0 / max(fps, 1)))
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=True,
    )
    return out_gif


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    args = p.parse_args()
    media = args.docs_dir / "media"
    jobs = [
        (args.docs_dir / "demo_replay.json", media / "tidy_kitchen.gif", "Tidy Kitchen (Zero-Oracle Ego-Depth)"),
        (args.docs_dir / "replays" / "wash_and_hang.json", media / "wash_and_hang.gif", "Washer Load, Spin & Rack Hang"),
        (args.docs_dir / "replays" / "iron_garment.json", media / "iron_garment.gif", "Closed-Loop Steam Ironing"),
        (args.docs_dir / "replays" / "fold_and_store.json", media / "fold_and_store.gif", "Fold & Store Behind Wardrobe Door"),
        (args.docs_dir / "replays" / "dcm_walk_push.json", media / "dcm_walk_push.gif", "DCM Walk + 15 N Push Recovery"),
    ]
    for src, dst, ttl in jobs:
        if src.is_file():
            out = _draw_replay_gif(src, dst, ttl)
            print(f"Rendered {out.name}: {out.stat().st_size / 1024.0:.1f} KB")


if __name__ == "__main__":
    main()
