"""Gate 0 smoke tests verifying core dependencies and repository invariants."""

from pathlib import Path


def test_core_imports() -> None:
    import matplotlib
    import mujoco
    import numpy as np
    import onnx
    import onnxruntime as ort
    import pydantic
    import scipy
    import yaml

    assert mujoco.__version__
    assert ort.__version__
    assert np.__version__
    assert scipy.__version__
    assert onnx.__version__
    assert pydantic.__version__
    assert matplotlib.__version__
    assert yaml.__version__


def test_repo_governance_files_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ["AGENTS.md", "WORK_BOARD.md", "Makefile", "pyproject.toml"]:
        assert (root / name).is_file(), f"Missing {name}"
