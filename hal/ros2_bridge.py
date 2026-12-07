"""Optional ROS 2 / DDS bridge with graceful non-ROS dictionary serialization."""

from __future__ import annotations

from typing import Any

import numpy as np

from hal.interface import ActuatorCommand, HardwareState


class ROS2Bridge:
    """Publishes JointState / Imu and parses ActuatorCommand messages cleanly."""

    def __init__(self, joint_names: list[str], node_name: str = "openbiped_hal_bridge") -> None:
        self.joint_names = list(joint_names)
        self.node_name = node_name
        self.ros2_available = False
        try:
            import rclpy  # type: ignore  # noqa: F401

            self.ros2_available = True
        except ImportError:
            self.ros2_available = False

    def to_joint_state_msg(self, state: HardwareState) -> dict[str, Any]:
        """Serialize HardwareState into sensor_msgs/JointState compatible dict."""
        sec = int(state.timestamp_s)
        nanosec = int((state.timestamp_s - sec) * 1e9)
        return {
            "header": {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": "pelvis"},
            "name": self.joint_names,
            "position": state.q.astype(float).tolist(),
            "velocity": state.dq.astype(float).tolist(),
            "effort": state.tau_measured.astype(float).tolist(),
        }

    def to_imu_msg(self, state: HardwareState) -> dict[str, Any]:
        """Serialize HardwareState IMU into sensor_msgs/Imu compatible dict."""
        sec = int(state.timestamp_s)
        nanosec = int((state.timestamp_s - sec) * 1e9)
        return {
            "header": {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": "imu_link"},
            "angular_velocity": {
                "x": float(state.imu_gyro[0]),
                "y": float(state.imu_gyro[1]),
                "z": float(state.imu_gyro[2]),
            },
            "linear_acceleration": {
                "x": float(state.imu_acc[0]),
                "y": float(state.imu_acc[1]),
                "z": float(state.imu_acc[2]),
            },
        }

    def from_actuator_cmd_msg(self, msg: dict[str, Any]) -> ActuatorCommand:
        """Parse an incoming ROS 2 / DDS actuator command dict into ActuatorCommand."""
        n = len(self.joint_names)
        return ActuatorCommand(
            q_des=np.asarray(msg["q_des"], dtype=np.float64).reshape(n),
            dq_des=np.asarray(msg.get("dq_des", np.zeros(n)), dtype=np.float64).reshape(n),
            kp=np.asarray(msg["kp"], dtype=np.float64).reshape(n),
            kd=np.asarray(msg["kd"], dtype=np.float64).reshape(n),
            t_ff=np.asarray(msg.get("t_ff", np.zeros(n)), dtype=np.float64).reshape(n),
        )
