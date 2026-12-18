"""Command-line interface for BVR."""

from __future__ import annotations

import argparse
import sys

from ..decomposer import Decomposer, DecompositionConfig
from ..engine import VoiceprintEngine
from ..errors import BvrError
from .common import (
    _add_runtime_options,
    _emit,
    _engine,
    _json_default,
    _make_config,
    _write_json,
)
from .decompose import _cmd_decompose
from .diarize import _cmd_diarize
from .evaluate import (
    _cmd_evaluate_diarization,
    _cmd_evaluate_separation,
)
from .evaluate import _cmd_evaluate_speaker as _evaluate_speaker_command
from .models import _analysis_exit, _cmd_analyze, _cmd_models, _print_models
from .parser import build_parser
from .profiles import _cmd_profiles
from .voiceprint import _cmd_calibrate, _cmd_enroll, _cmd_identify, _cmd_verify


def _cmd_evaluate_speaker(args: argparse.Namespace) -> int:
    """Run speaker evaluation while honoring patches to ``cli.VoiceprintEngine``."""
    return _evaluate_speaker_command(args, engine_cls=VoiceprintEngine)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BvrError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "Decomposer",
    "DecompositionConfig",
    "VoiceprintEngine",
    "_add_runtime_options",
    "_analysis_exit",
    "_cmd_analyze",
    "_cmd_calibrate",
    "_cmd_decompose",
    "_cmd_diarize",
    "_cmd_enroll",
    "_cmd_evaluate_diarization",
    "_cmd_evaluate_separation",
    "_cmd_evaluate_speaker",
    "_cmd_identify",
    "_cmd_models",
    "_cmd_profiles",
    "_cmd_verify",
    "_emit",
    "_engine",
    "_json_default",
    "_make_config",
    "_print_models",
    "_write_json",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
