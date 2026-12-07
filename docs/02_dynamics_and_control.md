# 2. Dynamics, Estimation & Whole-Body Control

## Analytical Kinematics (`control/kinematics.py`)
- Forward kinematics and geometric Jacobians $J_{\text{foot}}(q) \in \mathbb{R}^{6 \times 6}$ and $J_{\text{hand}}(q) \in \mathbb{R}^{3 \times 4}$ are computed in the right-handed pelvis frame (`+X` forward, `+Y` left, `+Z` up) directly from `config/robot_spec.yaml`.
- Damped Least-Squares (Levenberg-Marquardt) IK solves:
  $$\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e, \quad q \leftarrow \text{clip}(q + \Delta q, q_{\min}, q_{\max})$$
  achieving `< 1e-6 m` position accuracy across reachable leg and arm targets.

## Floating-Base State Estimation (`control/state_estimator.py`)
- **Attitude:** Complementary filter integrating noisy 6-axis IMU gyro at 500 Hz and correcting drift toward gravity using proper acceleration when $\|\mathbf{a}_{\text{imu}}\| \in [8.2, 11.4]\,\text{m/s}^2$.
- **Linear Velocity & Height:** Fuses stance-foot kinematic velocity $-R_{wb}(\mathbf{v}_{\text{foot}} + \boldsymbol{\omega} \times \mathbf{p}_{\text{foot}})$ with world-frame accelerometer integration.

## Whole-Body Balance & LIPM Walking (`control/balance_controller.py`, `control/gait_planner.py`)
- **Static Support Feedforward:** Maps distributed floor support force $-w_s M_{\text{upper}} g \hat{\mathbf{z}}$ through each stance leg Jacobian $\tau_{\text{ff}} = J_{\text{leg}}^T \mathbf{f}_{\text{foot}}$.
- **Ankle + Hip Feedback:** Sign-verified pitch, roll, yaw, and CoM/velocity tracking terms keep the humanoid upright under 25 N impulses (`max_tilt < 4 deg`) and coordinate sinusoidal LIPM lateral sway with smooth double-support weight blending during closed-loop bipedal stepping.
