"""Structured simulation telemetry logger and headless diagnostic plotter."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class TelemetryLogger:
    """Collects rollout time-series and exports JSONL, NPZ, and PNG diagnostics."""

    records: list[dict[str, Any]] = field(default_factory=list)

    def clear(self) -> None:
        self.records.clear()

    def log(
        self,
        time_s: float,
        com_pos: np.ndarray,
        pelvis_pos: np.ndarray,
        torso_rpy: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        tau: np.ndarray,
        tau_limit: np.ndarray,
        left_grf_z: float,
        right_grf_z: float,
    ) -> None:
        mech_power_w = float(np.sum(np.abs(tau * dq)))
        torque_ratio = float(np.max(np.abs(tau) / np.maximum(tau_limit, 1e-6)))
        self.records.append(
            {
                "time_s": float(time_s),
                "com_x": float(com_pos[0]),
                "com_y": float(com_pos[1]),
                "com_z": float(com_pos[2]),
                "pelvis_x": float(pelvis_pos[0]),
                "pelvis_y": float(pelvis_pos[1]),
                "pelvis_z": float(pelvis_pos[2]),
                "roll_deg": float(np.degrees(torso_rpy[0])),
                "pitch_deg": float(np.degrees(torso_rpy[1])),
                "yaw_deg": float(np.degrees(torso_rpy[2])),
                "max_torque_ratio": torque_ratio,
                "left_grf_z": float(left_grf_z),
                "right_grf_z": float(right_grf_z),
                "mech_power_w": mech_power_w,
                "q": q.astype(float).tolist(),
                "dq": dq.astype(float).tolist(),
                "tau": tau.astype(float).tolist(),
            }
        )

    def save_jsonl(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec) + "\n")
        return path

    def save_npz(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            raise ValueError("No telemetry records to save")
        np.savez(
            path,
            time_s=np.array([r["time_s"] for r in self.records]),
            com_pos=np.array([[r["com_x"], r["com_y"], r["com_z"]] for r in self.records]),
            pelvis_pos=np.array([[r["pelvis_x"], r["pelvis_y"], r["pelvis_z"]] for r in self.records]),
            torso_rpy_deg=np.array([[r["roll_deg"], r["pitch_deg"], r["yaw_deg"]] for r in self.records]),
            q=np.array([r["q"] for r in self.records]),
            dq=np.array([r["dq"] for r in self.records]),
            tau=np.array([r["tau"] for r in self.records]),
            left_grf_z=np.array([r["left_grf_z"] for r in self.records]),
            right_grf_z=np.array([r["right_grf_z"] for r in self.records]),
            mech_power_w=np.array([r["mech_power_w"] for r in self.records]),
        )
        return path

    def plot_diagnostics(self, out_png: Path, title: str = "OpenBiped Telemetry") -> Path:
        if not self.records:
            raise ValueError("Cannot plot empty telemetry")
        out_png.parent.mkdir(parents=True, exist_ok=True)

        t = np.array([r["time_s"] for r in self.records])
        com_x = np.array([r["com_x"] for r in self.records])
        com_y = np.array([r["com_y"] for r in self.records])
        com_z = np.array([r["com_z"] for r in self.records])
        pelvis_z = np.array([r["pelvis_z"] for r in self.records])
        roll = np.array([r["roll_deg"] for r in self.records])
        pitch = np.array([r["pitch_deg"] for r in self.records])
        tq_ratio = np.array([r["max_torque_ratio"] for r in self.records]) * 100.0
        l_grf = np.array([r["left_grf_z"] for r in self.records])
        r_grf = np.array([r["right_grf_z"] for r in self.records])
        power = np.array([r["mech_power_w"] for r in self.records])

        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
        fig.suptitle(title, fontsize=13, fontweight="bold")

        axes[0, 0].plot(t, com_x, label="CoM X (m)")
        axes[0, 0].plot(t, com_y, label="CoM Y (m)")
        axes[0, 0].set_ylabel("Position (m)")
        axes[0, 0].set_title("CoM Horizontal Trajectory")
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend(loc="best", fontsize=8)

        axes[0, 1].plot(t, pelvis_z, label="Pelvis Z (m)")
        axes[0, 1].plot(t, com_z, label="CoM Z (m)")
        axes[0, 1].set_ylabel("Height (m)")
        axes[0, 1].set_title("Vertical Height")
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend(loc="best", fontsize=8)

        axes[1, 0].plot(t, roll, label="Roll (deg)")
        axes[1, 0].plot(t, pitch, label="Pitch (deg)")
        axes[1, 0].axhline(15.0, color="r", linestyle="--", linewidth=0.8, alpha=0.6)
        axes[1, 0].axhline(-15.0, color="r", linestyle="--", linewidth=0.8, alpha=0.6)
        axes[1, 0].set_ylabel("Angle (deg)")
        axes[1, 0].set_title("Torso / Pelvis Attitude")
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend(loc="best", fontsize=8)

        axes[1, 1].plot(t, l_grf, label="Left Foot GRF Z")
        axes[1, 1].plot(t, r_grf, label="Right Foot GRF Z")
        axes[1, 1].plot(t, l_grf + r_grf, "--", label="Total GRF Z", alpha=0.7)
        axes[1, 1].set_ylabel("Force (N)")
        axes[1, 1].set_title("Foot Ground Reaction Forces")
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(loc="best", fontsize=8)

        axes[2, 0].plot(t, tq_ratio, color="tab:orange", label="Max Joint Torque % of Peak")
        axes[2, 0].axhline(100.0, color="r", linestyle="--", linewidth=0.8)
        axes[2, 0].set_xlabel("Time (s)")
        axes[2, 0].set_ylabel("Utilization (%)")
        axes[2, 0].set_title("Peak Actuator Torque Utilization")
        axes[2, 0].grid(True, alpha=0.3)
        axes[2, 0].legend(loc="best", fontsize=8)

        axes[2, 1].plot(t, power, color="tab:purple", label="Mechanical Power |τ·ω|")
        axes[2, 1].set_xlabel("Time (s)")
        axes[2, 1].set_ylabel("Power (W)")
        axes[2, 1].set_title("Instantaneous Mechanical Power")
        axes[2, 1].grid(True, alpha=0.3)
        axes[2, 1].legend(loc="best", fontsize=8)

        fig.tight_layout()
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        return out_png
