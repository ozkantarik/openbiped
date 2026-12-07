# OpenBiped ROS 2 / DDS Interface Specification

`hal/ros2_bridge.py` provides a clean topic mapping when `rclpy` is available, while remaining 100% importable and testable in lightweight non-ROS Python environments.

## Topic Mapping

| Topic | Message Type | Rate | Direction | Description |
| :--- | :--- | ---: | :--- | :--- |
| `/openbiped/joint_states` | `sensor_msgs/msg/JointState` | 500 Hz | Out | 23 active joint positions (rad), velocities (rad/s), measured efforts (N·m) |
| `/openbiped/imu/data` | `sensor_msgs/msg/Imu` | 500 Hz | Out | Pelvis 6-axis gyro (rad/s) and linear acceleration (m/s²) |
| `/openbiped/foot_contacts` | `std_msgs/msg/Float64MultiArray` | 500 Hz | Out | 8 foot contact forces `[L_fl, L_fr, L_bl, L_br, R_fl, R_fr, R_bl, R_br]` (N) |
| `/openbiped/actuator_cmd` | `openbiped_msgs/msg/ActuatorCmd` | 500 Hz | In | MIT-mode command arrays `(q_des, dq_des, kp, kd, t_ff)` |
| `/openbiped/safety_status` | `diagnostic_msgs/msg/DiagnosticStatus` | 50 Hz | Out | Watchdog heartbeat state, thermal derating flags, E-stop latch status |
