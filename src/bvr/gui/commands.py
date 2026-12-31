"""构建桌面端的分轨、转写命令并判断工程是否包含语音轨。"""

from __future__ import annotations

import json
from pathlib import Path

from ..timeline import TrackKind


def decompose_command(
    source: Path,
    output: Path,
    single: str,
    models_dir: str | None = None,
    *,
    mps: bool = False,
) -> list[str]:
    """拼出 `bvr decompose` 子进程参数，GUI 与测试共用同一份规则喵。"""
    args = [
        "-m",
        "bvr",
        "decompose",
        str(source),
        "--out",
        str(output),
        "--single",
        single,
        "--progress",
    ]
    if mps:
        args.extend(["--separator-device", "mps"])
    if models_dir:
        args.extend(["--models-dir", models_dir])
    return args


def transcribe_command(
    project: Path, *, use_itn: bool, models_dir: str | None = None
) -> list[str]:
    """拼出 `bvr transcribe` 子进程参数，按配置决定是否关闭 ITN 喵。"""
    args = ["-m", "bvr", "transcribe", str(project), "--progress"]
    if models_dir:
        args.extend(["--models-dir", models_dir])
    if not use_itn:
        args.append("--no-itn")
    return args


def _project_has_speech(project: Path) -> bool:
    """检查工程时间线里是否有 speech 轨，用来跳过无意义的 ASR 子进程喵。"""
    try:
        manifest = json.loads((project / "timeline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(manifest, dict):
        return False
    tracks = manifest.get("tracks")
    return isinstance(tracks, list) and any(
        isinstance(track, dict) and track.get("kind") == TrackKind.SPEECH.value
        for track in tracks
    )
