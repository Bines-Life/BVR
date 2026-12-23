"""Transcribe an audio file or enrich an existing timeline project."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..asr import Transcriber
from .common import _emit


def _cmd_transcribe(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser()
    if not source.exists():
        raise ValueError(f"输入不存在：{source}")
    transcriber = Transcriber(
        models_dir=args.models_dir,
        auto_download=not args.offline,
        language=args.language,
        num_threads=args.threads,
    )
    if source.is_dir() or source.suffix.lower() == ".json":
        timeline = transcriber.transcribe_project(source)
        root = source if source.is_dir() else source.parent
        _emit(
            timeline if args.json else str(root / "timeline.asr.json"),
            json_mode=args.json,
        )
    else:
        utterances = transcriber.transcribe(source)
        if args.json:
            _emit({"utterances": utterances}, json_mode=True)
        else:
            for u in utterances:
                print(f"[{u.start_ms / 1000:.3f}–{u.end_ms / 1000:.3f}] {u.text}")
    return 0
