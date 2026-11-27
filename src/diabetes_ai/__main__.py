"""Command-line interface for the staged experiment."""

import argparse
import importlib
import sys
from pathlib import Path

from . import __version__
from .config import ConfigurationError, load_config
from .provenance import ArtifactError
from .schema import SchemaNotAuditedError
from .stages import STAGE_DEPENDENCIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m diabetes_ai",
        description="Reported survey-status classification; no diagnosis or onset forecast.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in STAGE_DEPENDENCIES:
        command = commands.add_parser(name, help=f"{name} stage")
        default = "config/experiment.yaml" if name in ("audit", "split") else "config/experiment_train.yaml"
        command.add_argument("--config", type=Path, default=Path(default))
        if name == "evaluate":
            command.add_argument("--frozen", type=Path, required=True, metavar="MANIFEST")
        if name == "predict":
            command.add_argument("--answers", type=Path, required=True, metavar="JSON_FILE")
    validate = commands.add_parser("validate-config", help="Validate configuration without reading data")
    validate.add_argument("--config", type=Path, default=Path("config/experiment.yaml"))
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "validate-config":
            print(f"Configuration valid: {args.config}; sha256={config.sha256}")
            print("Configuration validity is not stage readiness; check the relevant artifact manifests.")
            return 0
        handlers = {
            "audit": ("data", "audit"),
            "split": ("data", "split"),
            "select-features": ("features", "select_features"),
            "train": ("training", "train"),
            "tune-policy": ("policy", "tune_policy"),
            "evaluate": ("metrics", "evaluate"),
            "predict": ("inference", "predict"),
        }
        module_name, function_name = handlers[args.command]
        handler = getattr(importlib.import_module(f".{module_name}", package="diabetes_ai"), function_name)
        if args.command == "evaluate":
            handler(config, args.frozen)
        elif args.command == "predict":
            handler(config, args.answers)
        else:
            handler(config)
    except (ConfigurationError, ArtifactError, SchemaNotAuditedError, OSError, KeyError, ValueError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
