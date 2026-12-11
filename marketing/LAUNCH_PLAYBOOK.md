# OpenBiped Launch & Community Promotion Playbook

Authentic launch templates for introducing **OpenBiped** (`https://github.com/ozkantarik/openbiped`) to robotics engineers, AI researchers, and open-source contributors.

---

## 1. Show HN (Hacker News)

**Title:** `Show HN: OpenBiped – MIT-licensed 32-DoF humanoid stack in MuJoCo + ONNX + MCP`

**Post Body:**
Hi HN! When I was a kid, I wanted a robot (especially Sony's Aibo, which was $3,500 at the time and out of reach). Most people still don't have physical humanoid hardware at home—but if affordable humanoids arrive soon, the bottleneck for builders and AI hobbyists will be open, inspectable software.

So we built **OpenBiped** (`https://github.com/ozkantarik/openbiped`, MIT License): a clean-room, hardware-agnostic humanoid stack that installs via `pip install -e ".[dev]"` and runs headless at 500 Hz on CPU (both x86_64 and ARM64):

- **Single-source YAML (`config/robot_spec.yaml`)** -> procedurally generates synchronized **32-DoF MJCF & URDF** + QDD motor BOM (`$7,130` prototype estimate).
- **Classical Whole-Body Control & LIPM Gait:** Analytical FK/IK (`1.86e-7 m` leg IK error), complementary IMU/contact state estimator, 10s standing under 25 N lateral/frontal pushes (`1.91°` max tilt), and closed-loop walking.
- **Series 2 Domestic Household Chores (real MuJoCo contact physics, zero welds/teleports):** Pick-and-place ceramic cup (`79.1 N` grip), countertop sponge wiping, T-bar drawer opening (`14.6 cm`), and approach-walk + bimanual box lift.
- **Pure-NumPy PPO -> ONNX Runtime (`0.13 ms` @ 50 Hz)** + **SafetySupervisor** (20 ms watchdog, thermal derating, E-stop latch) + **JSON-RPC MCP Server** so any LLM/AI agent can safely command the robot.

Would love feedback from robotics and RL folks—and PRs for new household chores, controllers, or sim-to-real drivers!

---

## 2. X / Twitter Launch Thread

**Tweet 1/5:**
Most people don't own a $16k+ humanoid robot yet—so how do you build, train, and test humanoid software with AI today?

Meet **OpenBiped** (MIT Open Source): a full-stack, 32-DoF humanoid robot simulator, controller, ONNX RL pipeline & MCP server that runs on your laptop. 🧵👇
https://github.com/ozkantarik/openbiped

**Tweet 2/5:**
Every part starts from one file (`config/robot_spec.yaml`):
✅ Parametric 32-DoF MJCF + URDF (`31.1 kg`, `1.30 m`)
✅ QDD motor BOM & 48V thermal budget
✅ 500 Hz MuJoCo physics + domain randomization
✅ Analytical FK/IK (`1.86e-7 m` accuracy) + 25 N push recovery (`1.91°` max tilt)

**Tweet 3/5:**
Series 2 focuses on real everyday household chores in MuJoCo (no fake welds—pure contact friction):
☕ Pick & place a cup (`79 N` grip, `10.2 cm` lift)
🧽 Wipe a kitchen counter (`7.8 cm` sweep)
🗄️ Pull open a sliding drawer (`14.6 cm`)
📦 Walk up & bimanually lift a parcel (`8.0 cm`)

**Tweet 4/5:**
Built for AI-assisted robotics:
🧠 Exposes bounded skills (`run_household_chore`, `walk_velocity`, `point_hand`, `emergency_stop`) over **MCP (Model Context Protocol)**
⚡ Pure-NumPy PPO exports straight to **ONNX Runtime** (`0.13 ms` inference)
🛡️ Non-bypassable `SafetySupervisor` + MIT CAN-FD codec

**Tweet 5/5:**
You don't need hardware to contribute. Pick an issue, add a new household chore or RL reward, run `make verify-all`, and open a PR!
Star & fork: https://github.com/ozkantarik/openbiped

---

## 3. Reddit (`r/robotics`, `r/MachineLearning`, `r/LocalLLaMA`)

**Title:** `OpenBiped (MIT): Open-source 32-DoF humanoid stack in MuJoCo (whole-body control, ONNX RL, CAN-FD HAL, household chores & MCP server)`

*(Include architecture diagram, `make verify-all` benchmarks, and direct call for PRs on new chores, MuJoCo environments, and real CAN-FD hardware adapters.)*

---

## 4. LinkedIn / Dev.to Article Hook

- **Headline:** *Why We Built an Open-Source Humanoid Stack Before Owning a Humanoid*
- **Core Thesis:** Software is the true leverage layer. By standardizing parametric MJCF/URDF descriptions, hardware-agnostic HAL + CAN-FD safety, ONNX policy deployment, and MCP AI tool interfaces inside MuJoCo, contributors worldwide can co-develop domestic robot skills today.
