# 07 — Open-Source Humanoid Competitive Benchmark & Architecture Moat

We conducted an empirical audit across **12 leading open-source robotics repositories** (via GitHub API) and **8 hardware/DIY YouTube builds** (via extracted transcripts, including *Berkeley Humanoid Lite*, *Open Duck Mini*, *James Bruton Cycloidal Biped/OpenDog*, *Aaed Musa Internal Cycloidal Actuator*, *OpenHomie*, *K-Bot*, and *ROBOTO Origin*) to benchmark OpenBiped (`v0.3.0`) honestly and integrate the strongest ideas from every ecosystem.

## 1. Side-by-Side Comparison Matrix

| Feature / Capability | **OpenBiped (`v0.3.0`)** | **Berkeley Humanoid Lite** | **Open Duck Mini** | **OpenHomie / ROBOTO** | **Asimov-1** | **LeRobot** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DoF / Scale** | **32 DoF · 1.30 m · 31.1 kg** | 22 DoF · ~1.0 m · 16 kg | ~14 DoF · 42 cm · 2.1 kg | 23–29 DoF · Full/Mid | 25 DoF · 1.2 m · 35 kg | Arm / Mobile Base |
| **Hardware Cost Tier** | **$2,842 DIY** / $8,269 Pro | < $5,000 | < €400 | $4k–$15k+ | $5k–$10k+ est. | $250–$6,500 (Arms) |
| **Physical Walking Prototype** | Sim & SIL CAN-FD *(hardware WIP)* | **Yes (real biped)** | **Yes (real mini biped)** | Yes | CAD/BOM only | **Yes (arms)** |
| **DIY 3D-Printed Cycloidals** | **4 Watertight `<=210mm` STLs (10:1 / 8:1)** | **Yes (`M6C12`/`5010`)** | Direct bus servo | Planetary / QDD | CNC + MJF | 3D/servo arms |
| **Editable CAD Formats** | **`.step` (AP214 Env.) + `.scad` + 28 STLs** | Full Onshape / STEP | STL + Onshape | STEP / URDF | **Full STEP + Manifest** | URDF / STL |
| **Zero-GPU Setup & WebGL UI** | **Pure CPU MuJoCo + Three.js + Docker** | Requires NVIDIA Isaac Lab | PyTorch RL on GPU | GPU RL training | None | GPU heavy |
| **Sim2Real Gear Backlash Model** | **Yes (`0.0–0.012 rad` hinge deadzone)** | Link/gain DR | **Yes (`0.5°` slop)** | Force/mass DR | None | N/A |
| **Variable Squat-Walk Control** | **`0.58–0.75 m` slew-limited DCM gait** | Standard height | Standard height | **Yes (squat-walk)** | None | N/A |
| **Domestic Chores & Quick-Release** | **10 Chores + `OB-QR-54` + SpatialMemory** | Locomotion only | Locomotion + bark | Squats/locomotion | None | Tabletop Pick/Place |
| **LeRobot + ONNX + MCP + Local LLM** | **Built-in (NumPy BC + Ollama/Gemma + MCP)** | No | Gemma 4 demo | Exoskeleton teleop | No | **Yes (Ecosystem Std)** |
| **Non-Bypassable Safety & Eval** | **`SafetySupervisor` + Cloud Lease + `openbiped eval`** | Basic limits | Basic limits | Basic limits | None | External (`inspect-robots`) |

## 2. Key Engineering Takeaways Incorporated Into OpenBiped

1. **Sub-$3,500 DIY Cycloidal Hardware Path (*Berkeley Humanoid Lite* + *James Bruton* + *Aaed Musa*):**
   - Added [`cad/diy_actuator_cad.py`](../cad/diy_actuator_cad.py) generating **4** watertight 1-component `<=210 mm` bed-compatible cycloidal discs and scalloped ring-pin housings (`OB-CYC-8308` 10:1 and `OB-CYC-5010` 8:1), paired with `openbiped bom --tier diy-cycloidal` (`$2,842.00` total, `27.487 kg`) rated honestly at realistic `34 / 26 / 6 / 4 N·m` peak indoor research limits.
2. **Editable CAD Beyond Static STLs (*James Bruton* + *Asimov-1*):**
   - Added [`cad/step_exporter.py`](../cad/step_exporter.py) generating ISO 10303-21 AP214 **`cad/openbiped_assembly.step`** (parametric kinematic B-Rep mass envelope) and **`cad/openbiped_parametric.scad`** (editable OpenSCAD assembly with torso Mini-PC cavity) driven automatically from `config/robot_spec.yaml`.
3. **Gear Slop Sim2Real Robustness (*Open Duck Mini*):**
   - Added rotary-hinge gear backlash simulation (`backlash_range_rad = (0.0, 0.012)` rad, excluded automatically on prismatic slide finger joints) directly inside [`sim/domain_rand.py`](../sim/domain_rand.py) and [`sim/engine.py`](../sim/engine.py).
4. **Decoupled Variable-Height Squat-Walk (*OpenHomie*):**
   - Extended [`control/gait_planner.py`](../control/gait_planner.py), `BehaviorArbiter`, `OpenBipedMCPServer`, and Three.js Studio to support slew-rate-limited target pelvis height (`[0.58, 0.75] m`) for low-shelf reaching and crouch-walking.
5. **LeRobot Episode Export & Interactive Web Teleop (*LeRobot* + *BotBrain*):**
   - Added [`learning/lerobot_bridge.py`](../learning/lerobot_bridge.py) (`openbiped lerobot --episodes 2 --train-onnx`) exporting LeRobot v2 manifests (`meta/info.json`, `episodes.jsonl`, `tasks.jsonl`, phase-conditioned `[q, dq, rpy, pz, vx, pz_cmd, sinφ, cosφ]` episodes) with pure-NumPy Behavioral Cloning to verified ONNX, plus live Studio teleop & demo capture.
6. **Auditable Physical AI Scorecard & Offline Edge LLM (*Inspect-Robots* + *Open Duck Mini Gemma 4*):**
   - Added [`scripts/eval_harness.py`](../scripts/eval_harness.py) (`openbiped eval`) auditing zero-oracle depth perception (`5.2 mm` cup error), 25 N push recovery (`0.706°` tilt), squat-walk under gear backlash (`2.959°` tilt, `0.0507 m` forward progress), and MCP safety rejection (`100.0%` score).
   - Added [`cognitive/local_llm_adapter.py`](../cognitive/local_llm_adapter.py) (Ollama/llama.cpp/Gemma `/v1/chat/completions` + deterministic offline fallback) and root [`Dockerfile`](../Dockerfile) + [`docker-compose.yml`](../docker-compose.yml).

## 3. Honest Limitations & Next Real-World Steps

- **Physical Prototype Verification:** All physics results (`43 / 43 pytest`, `100%` eval scorecard) are verified in headless 500 Hz MuJoCo and SIL CAN-FD/SocketCAN tests. Building and videotaping the first physical `OB-CYC-8308` leg benchtest is the highest-impact community milestone.
- **CAD Resolution:** `openbiped_assembly.step` currently exports the parametric kinematic B-Rep mass envelope alongside 28 watertight printable STLs (`humanoid` + `extensions` + `diy_actuators`); full fastener-level STEP export is planned via `cadquery` in an optional extra.
