"""转写子命令：既能把单个音频转成文本，也能给已有 timeline 工程补上 ASR 结果喵。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..asr import Transcriber
from ..progress import StderrProgress
from .common import _emit


def _cmd_transcribe(args: argparse.Namespace) -> int:
    """执行 `bvr transcribe`，按输入是工程/时间线还是裸音频走不同分支喵。"""
    source = Path(args.source).expanduser()
    if not source.exists():
        raise ValueError(f"输入不存在：{source}")
    is_project = source.is_dir() or source.suffix.lower() == ".json"
    if args.quiet_vad and is_project:
        raise ValueError("--quiet-vad 只适用于单个音频文件，不能用于工程转写")
    # 终端里默认显示单行进度；管道或重定向时保持安静，除非显式加了 --progress喵。
    reporter = StderrProgress() if args.progress or sys.stderr.isatty() else None
    try:
        transcriber = Transcriber(
            models_dir=args.models_dir,
            auto_download=not args.offline,
            language=args.language,
            num_threads=args.threads,
            use_itn=not args.no_itn,
            progress=reporter,
        )
        tracker = getattr(transcriber, "progress_tracker", None)
        # 目录或 .json 视为工程输入；否则按普通音频文件逐段转写。
        if is_project:
            timeline = transcriber.transcribe_project(source)
            # 工程输入时结果路径固定落在工程根目录下，方便统一查找。
            root = source if source.is_dir() else source.parent
            _emit(
                timeline if args.json else str(root / "timeline.asr.json"),
                json_mode=args.json,
            )
        else:
            if tracker is not None:
                tracker.start("decode", detail="正在检测语音区间")

            def report(local: float | None, detail: str) -> None:
                """把单条音频的局部进度转给总进度跟踪器喵。"""
                if tracker is not None:
                    tracker.update("decode", local, detail=detail)

            if args.quiet_vad:
                utterances = transcriber.transcribe(
                    source,
                    quiet_vad=True,
                    progress=report if tracker is not None else None,
                )
            elif tracker is not None:
                utterances = transcriber.transcribe(source, progress=report)
            else:
                utterances = transcriber.transcribe(source)
            if tracker is not None:
                tracker.finish("decode", detail="转写完成")
            if args.json:
                _emit({"utterances": utterances}, json_mode=True)
            else:
                for u in utterances:
                    print(f"[{u.start_ms / 1000:.3f}–{u.end_ms / 1000:.3f}] {u.text}")
    finally:
        if reporter is not None:
            reporter.close()
    return 0
