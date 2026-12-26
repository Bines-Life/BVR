"""转写子命令：既能把单个音频转成文本，也能给已有 timeline 工程补上 ASR 结果喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..asr import Transcriber
from .common import _emit


def _cmd_transcribe(args: argparse.Namespace) -> int:
    """执行 `bvr transcribe`，按输入是工程/时间线还是裸音频走不同分支喵。"""
    source = Path(args.source).expanduser()
    if not source.exists():
        raise ValueError(f"输入不存在：{source}")
    transcriber = Transcriber(
        models_dir=args.models_dir,
        auto_download=not args.offline,
        language=args.language,
        num_threads=args.threads,
        use_itn=not args.no_itn,
    )
    # 目录或 .json 视为工程输入；否则按普通音频文件逐段转写。
    if source.is_dir() or source.suffix.lower() == ".json":
        timeline = transcriber.transcribe_project(source)
        # 工程输入时结果路径固定落在工程根目录下，方便统一查找。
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
