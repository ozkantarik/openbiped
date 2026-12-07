"""Gate 1 tests for parametric MJCF/URDF generation, BOM, and validation."""


from description.generator import generate_all, load_spec
from hardware.sizing import export_hardware_artifacts
from scripts.validate_model import validate_all


def test_generate_and_validate_model() -> None:
    manifest = generate_all()
    assert manifest.is_file()
    validate_all()


def test_bom_and_power_budget_margins() -> None:
    csv_path, json_path, md_path = export_hardware_artifacts()
    assert csv_path.is_file()
    assert json_path.is_file()
    assert md_path.is_file()

    import json

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    spec = load_spec()
    assert len([r for r in payload["line_items"] if r["category"] == "Actuator"]) == len(spec["joints"])
    budget = payload["budget"]
    assert budget["squat_knee"]["peak_margin_x"] >= 1.5
    assert budget["walk_knee_pitch"]["peak_margin_x"] >= 1.5
    assert budget["walking_runtime_hours"] >= 1.0
