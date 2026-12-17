# OpenBiped Launch & Community Promotion Playbook (`v0.3.0`)

Authentic launch templates for introducing **OpenBiped** (`https://github.com/ozkantarik/openbiped`) — **"The Laptop-First, MCP-Native Domestic Humanoid Stack"** — to robotics engineers, embodied-AI builders, and open-source contributors.

- **Live Zero-Install 3D Demo (GitHub Pages):** `https://ozkantarik.github.io/openbiped/`
- **8 Starter Contributor Issues (`good first issue`):** `https://github.com/ozkantarik/openbiped/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22`

---

## 1. Show HN (Hacker News)

**Title:** `Show HN: OpenBiped – MIT-licensed 32-DoF humanoid stack in MuJoCo + Ego-Depth + MCP (zero GPU)`

**Post Body:**
Hi HN! When I was a kid, I wanted a robot (especially Sony's Aibo, $3,500 at the time and out of reach). Most people still don't have a $16k+ humanoid at home—yet if affordable humanoid hardware arrives soon, the real leverage layer for builders and AI hobbyists is open, inspectable software.

So we built **OpenBiped** (`https://github.com/ozkantarik/openbiped`, MIT License): a clean-room, laptop-first humanoid robotics stack that runs at 500 Hz on CPU (Linux, macOS, x86_64 & ARM64 — zero GPU/X11 needed):

- **Single-source YAML (`config/robot_spec.yaml`) -> 5-Minute Custom Humanoid:** Procedurally compiles synchronized **32-DoF MJCF & URDF**, QDD motor BOM, and 48V thermal budget.
- **Zero-Oracle Ego-Depth (`perception/`):** CPU `mujoco.mj_multiRay` depth camera (`~0.7 ms/frame`), tabletop RANSAC/median object clustering, and active 2-DoF neck gaze (`neck_yaw`/`neck_pitch`) so manipulation works under rotated base yaws and noisy depth without touching ground-truth `data.xpos`.
- **Capture-Point (DCM) Walking & 14-DoF Residual ONNX RL:** Analytical FK/IK (`< 1e-6 m`), stance-anchor IMU/contact state estimation, Capture-Point walking + `SE2WaypointNavigator`, and pure-CPU vectorized PPO exported to ONNX Runtime (`< 0.3 ms` @ 50 Hz).
- **Persistent Domestic Chores (`tidy_kitchen` & `laundry_wardrobe`):** Kitchen pick-and-place mug, countertop wiping, T-bar drawer pulling, walk + bimanual box carrying, **washing machine load/spin/rack-hang (`wash_and_hang_laundry`), steam ironing (`iron_garment`), folding into a hinged wardrobe (`fold_and_store_wardrobe`), and multilingual Turkish/English `SpatialMemory` retrieval (`fetch_remembered_item`)**—all routed through a non-bypassable **`SafetySupervisor`** (20 ms watchdog, thermal derating, E-stop latch) and **`LinuxSocketCANHAL`** MIT CAN-FD codec.
- **Zero-GPU WebGL Studio + MCP Bridge (`openbiped studio` / `openbiped mcp --studio`):** Orbit the kitchen & laundry room in your browser with live depth heatmap, apply `25 N` pushes, or plug Claude/Cursor directly into the unified simulation over JSON-RPC stdio MCP.

Check out the 1-click 3D browser replay at `https://ozkantarik.github.io/openbiped/`, run the 1-click Colab notebook, or pick up a starter chore with `@register_chore` in ~35 lines! **31/31 pytest tests pass cleanly on CPU.**

---

## 2. X / Twitter Launch Thread

**Tweet 1/5:**
Most developers don't own a $16k+ humanoid or an RTX cluster—so how do you build, train, and test embodied AI + household humanoid skills on your laptop today?

Meet **OpenBiped v0.3.0** (MIT): The Laptop-First, MCP-Native Domestic Humanoid Stack. 🧵👇
Live 3D browser demo (zero install): https://ozkantarik.github.io/openbiped/

**Tweet 2/5:**
One CLI, zero GPU/OpenGL needed:
⚡ `openbiped doctor` -> checks 32-DoF MuJoCo + CPU `mj_multiRay` depth
🌐 `openbiped studio` -> streams WebGL Three.js + depth HUD + interactive 25N pushes to your browser
🔌 `openbiped mcp --studio` -> Claude/Cursor commands the live robot over JSON-RPC!

**Tweet 3/5:**
Real MuJoCo physics—no teleporting welds, no oracle object cheating:
👁️ 64×48 CPU ego-depth + active 2-DoF neck gaze tracking
☕ Pick & place ceramic mug + 🧽 wipe counter + 🗄️ open drawer
🧺 Load washer door, spin drum & hang laundry on drying rack
🫧 Steam iron garment & fold behind hinged wardrobe door
🧠 Bilingual `SpatialMemory`: remember clothes/items & fetch by voice ("gömlek", "eşya")
🤖 Autonomous SE(2) docking + bimanual 0.35 kg box lift

**Tweet 4/5:**
Built for Sim-to-Real hardware builders too:
🔧 Fork `config/robot_spec.yaml` to compile your own custom morphology + BOM in 5 min
🛡️ Non-bypassable `SafetySupervisor` + `LinuxSocketCANHAL` MIT CAN-FD frames (Damiao / MyActuator / RobStride / ODrive)
🧠 14-DoF Residual ONNX PPO (`< 0.3 ms` @ 50 Hz)

**Tweet 5/5:**
Want to add a new household skill (`@register_chore`)?
Write one 35-line Python file (`examples/chore_template.py`), run `openbiped benchmark --quick`, and our PR bot posts a Sim2Real Stress Scorecard!

8 starter issues open now (`#9–#16`): https://github.com/ozkantarik/openbiped

---

## 3. Reddit (`r/robotics`, `r/LocalLLaMA`, `r/MachineLearning`)

**Title:** `OpenBiped v0.3.0 (MIT): Zero-GPU MuJoCo Humanoid Stack with CPU Ego-Depth, Capture-Point Gait, 14-DoF Residual ONNX RL, SocketCAN HAL & Live WebGL MCP Studio`

*(Highlight the `uvx`/CLI quickstart, live GitHub Pages 3D replay, `@register_chore` 35-line plugin SDK, and open `#9–#16` contributor tasks.)*
