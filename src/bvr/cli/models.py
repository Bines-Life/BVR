"""CLI commands for model management and audio inspection."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

from ..models import ensure_asr_models, ensure_models, model_status
from ..models.manifest import ASR_ASSETS
from ..types import AnalysisStatus
from .common import _emit, _engine


def _print_models(rows: list[dict]) -> None:
    for row in rows:
        state = (
            "valid" if row["valid"] else ("invalid" if row["present"] else "missing")
        )
        print(
            f"{row['key']:24s} {state:8s} {row['size'] / 1024 / 1024:6.1f} MiB  {row['path']}"
        )


def _cmd_models(args: argparse.Namespace) -> int:
    if args.models_command == "status":
        rows = model_status(args.models_dir)
        if args.json:
            _emit(rows, json_mode=True)
        else:
            _print_models(rows)
        return 0
    print("正在校验并按需下载模型…", file=sys.stderr)
    if args.asr_only:
        root = ensure_asr_models(args.models_dir)
        rows = model_status(root, assets=ASR_ASSETS)
        if args.json:
            _emit({"models": rows}, json_mode=True)
        else:
            _print_models(rows)
        return 0
    paths = ensure_models(
        args.models_dir,
        include_denoiser=not args.no_denoiser,
        include_semantic=not args.no_semantic,
        include_diarization=not args.voiceprint_only,
        include_target_extraction=not args.voiceprint_only,
        include_blind_separation=not args.voiceprint_only,
        include_wideband=not args.voiceprint_only,
        include_cinematic=args.cinematic_vocals,
        include_music_separation=not args.voiceprint_only,
        include_eres2net=True,
        include_wespeaker_en=True,
        include_titanet=args.titanet,
        download=True,
    )
    rows = model_status(args.models_dir)
    if args.json:
        _emit({"paths": asdict(paths), "models": rows}, json_mode=True)
    else:
        _print_models(rows)
    return 0


def _analysis_exit(report) -> int:
    return 0 if report.status is AnalysisStatus.READY else 2


def _cmd_analyze(args: argparse.Namespace) -> int:
    report = _engine(args).analyze(args.audio)
    if args.json:
        _emit(report, json_mode=True)
    else:
        print(f"状态: {report.status.value} ({report.reason})")
        print(
            f"时长: {report.duration_seconds:.2f}s，有效人声: {report.speech_seconds:.2f}s"
        )
        print(f"质量: {report.quality.score:.3f}，语音占比: {report.speech_ratio:.2%}")
        for region in report.regions:
            decision = "accepted" if region.accepted else "rejected"
            enhanced = " +denoised" if region.denoised else ""
            print(
                f"  {region.start_seconds:6.2f}-{region.end_seconds:6.2f}s "
                f"{decision}{enhanced} speech={region.final_speech_probability:.3f} "
                f"noise={region.residual_interference_probability:.3f}"
            )
        for warning in report.warnings:
            print(f"提示: {warning}")
    return _analysis_exit(report)
