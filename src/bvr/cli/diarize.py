"""独立的说话人日志子命令，只跑 diarization 并输出 RTTM/JSON 喵。"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ..audio import load_audio
from ..models import ensure_models
from ..separation import SherpaDiarizer
from ._output import NewOutput
from .common import _emit


def _uri(stem: str) -> str:
    """RTTM 以空白分列。先转义原有百分号，避免与编码后的空白混淆。"""
    return "".join(quote(ch) if ch == "%" or ch.isspace() else ch for ch in stem)


def _cmd_diarize(args: argparse.Namespace) -> int:
    """执行 `bvr diarize`：准备日志模型、跑 `SherpaDiarizer`，按需写 RTTM 并打印结果喵。"""
    output = NewOutput(args.rttm) if args.rttm is not None else None
    if os.path.basename(args.audio) in ("", ".", "..") or "\0" in os.fspath(args.audio):
        raise ValueError("请指定音频文件")
    try:
        source = Path(args.audio).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"无法解析音频路径：{args.audio}") from exc
    audio = load_audio(source).samples
    # 只按需取日志相关模型；只有选了 eres2net_base 嵌入时才顺带取它。
    paths = ensure_models(
        args.models_dir,
        include_denoiser=False,
        include_semantic=False,
        include_diarization=True,
        include_eres2net=args.embedding == "eres2net_base",
        download=not args.offline,
    )
    assert paths.pyannote_segmentation is not None
    # 线程数缺省同样用 2，和 decompose 保持一致。
    diarizer = SherpaDiarizer(
        paths.pyannote_segmentation,
        paths.speaker_model(args.embedding)[0],
        num_speakers=args.num_speakers,
        cluster_threshold=args.cluster_threshold,
        speaker_count_mode=args.speaker_count_mode,
        min_speaker_eigengap=args.min_speaker_eigengap,
        max_speakers=args.max_speakers,
        batch_size=args.diarization_batch_size,
        boundary_padding_seconds=args.boundary_padding,
        num_threads=args.threads or 2,
    )
    result = diarizer.process(audio, diarizer.sample_rate)
    uri = _uri(source.stem)
    # 生成标准 RTTM 行；说话人编号统一补成两位数，如 speaker_01。
    lines = [
        f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> "
        f"speaker_{segment.speaker:02d} <NA> <NA>"
        for segment in result.segments
    ]
    # 没有分段时不写多余空行，空文件就保持为空。
    if output is not None:
        output.write_text("\n".join(lines) + ("\n" if lines else ""))
    if args.json:
        payload: dict[str, Any] = {
            "speakers": result.num_speakers,
            "segments": [asdict(segment) for segment in result.segments],
        }
        if result.clustering is not None:
            payload["clustering"] = result.clustering
        _emit(
            payload,
            json_mode=True,
        )
    else:
        print(
            f"speakers={result.num_speakers} segments={len(result.segments)}"
            + (f" rttm={args.rttm}" if args.rttm else "")
        )
    return 0
