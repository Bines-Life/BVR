"""构建桌面端的分轨、转写命令并判断工程是否包含语音轨。"""

from __future__ import annotations

import os
from pathlib import Path

from .._paths import absolute_path, io_path, raw_path
from ..asr.project_io import read_json, version
from ..errors import BvrError
from ..timeline import TrackKind


def requested_input(source: Path | str) -> Path:
    """保留输入别名并固定工作目录。Path 构造前检查末尾的目录约束。"""
    try:
        if not os.fspath(source) or "\0" in os.fspath(source):
            raise ValueError("需要输入路径")
        path = absolute_path(raw_path(source).expanduser())
        if os.path.basename(source) in ("", ".", "..") and not io_path(path).is_dir():
            raise NotADirectoryError(source)
        return path
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无效的试听路径：{source}") from exc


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
        path = io_path(project) / "timeline.json"
        if version(path) is None:
            return False
        manifest = read_json(path)
    except (OSError, RuntimeError, ValueError, BvrError):
        return False
    tracks = manifest.get("tracks")
    return isinstance(tracks, list) and any(
        isinstance(track, dict) and track.get("kind") == TrackKind.SPEECH.value
        for track in tracks
    )
