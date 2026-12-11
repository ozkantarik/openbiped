# Contributing to OpenBiped

Welcome! OpenBiped is built so anyone—human engineers and AI coding agents alike—can develop, test, and contribute humanoid robotics software **without needing physical hardware**.

## Quick Setup

```bash
git clone https://github.com/ozkantarik/openbiped.git
cd openbiped
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
openbiped doctor
make verify-all
```

## Ways to Contribute

1. **Add a New Household Chore in ~35 Lines (`examples/chore_template.py` + `@register_chore`)**
   - Decorate your chore with `@register_chore("my_chore", "...")` using [`examples/chore_template.py`](examples/chore_template.py) as a starting template.
   - Use `EgocentricDepthCamera` (`perception/`) — no world-oracle ground-truth `data.xpos` access!
   - Every registered chore automatically appears in `openbiped chore list`, `OpenBipedMCPServer` (`tools/list`), and the PR Sim2Real Benchmark Bot!

2. **Improve Capture-Point / RL Locomotion Policies (`control/`, `learning/`)**
   - Tune Capture-Point (DCM) or `SE2WaypointNavigator` in `control/gait_planner.py`.
   - Train the 14-DoF Residual PPO (`learning/residual_env.py`, `learning/vec_ppo.py`, `scripts/train_residual_walk.py`) and verify `< 2.0 ms` inference in `control/policy_runner.py`.

3. **Hardware Drivers, Custom Morphologies & WebGL Studio (`hal/`, `config/`, `viz/`)**
   - Fork `config/robot_spec.yaml` in 5 minutes ([docs/CUSTOM_HUMANOID_IN_5_MIN.md](docs/CUSTOM_HUMANOID_IN_5_MIN.md)).
   - Extend `LinuxSocketCANHAL` (`hal/socketcan_hal.py`) for Damiao / MyActuator / RobStride / ODrive actuators — never bypass `SafetySupervisor` (`hal/safety.py`).
   - Add telemetry sparklines or controls to `viz/static/index.html` (`openbiped studio`).

See active **[Good First Chore issues](https://github.com/ozkantarik/openbiped/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)**!

## Pull Request Rules

- Read [AGENTS.md](AGENTS.md) for coordinate conventions (`+X` forward, `+Y` left, `+Z` up) and safety invariants.
- Run `make validate`, `ruff check .`, and `pytest` before opening a PR.
- Never relax a physics threshold to make a failing test pass—diagnose and fix the underlying dynamics or control gains.
