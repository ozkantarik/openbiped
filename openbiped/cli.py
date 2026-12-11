"""`openbiped` CLI: generate and validate robot presets from a YAML spec."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from description.generator import DEFAULT_SPEC_PATH, REPO_ROOT, generate_all, load_spec
from scripts.validate_model import validate_model


def _default_output_root(spec_path: Path) -> Path:
    spec = load_spec(spec_path)
    return REPO_ROOT / "build" / str(spec["robot"]["name"])


def _cmd_validate(args: argparse.Namespace) -> int:
    spec_path = Path(args.config)
    if args.output is not None:
        out_root = Path(args.output)
    elif spec_path.resolve() == DEFAULT_SPEC_PATH.resolve():
        out_root = None
    else:
        out_root = _default_output_root(spec_path)

    generate_all(spec_path, out_root)
    validate_model(spec_path, out_root)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openbiped", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="Generate and validate a robot preset")
    validate.add_argument(
        "--config",
        default=str(DEFAULT_SPEC_PATH),
        help="Path to a robot YAML spec (default: config/robot_spec.yaml)",
    )
    validate.add_argument(
        "--output",
        default=None,
        help="Directory for generated MJCF/URDF/manifest (default: in-repo build/<robot>)",
    )
    validate.set_defaults(func=_cmd_validate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"openbiped {args.command} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
