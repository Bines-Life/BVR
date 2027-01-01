"""从 BVR 工程的整长背景残差中找出未分配给对白或歌声的区间。"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from ..audio import _sample_rate
from ..errors import AudioLoadError, BvrError
from ..timeline import TrackKind
from .ordered import _text
from .project import (
    _audio_path,
    _duration,
    _project_root,
    _read_clips,
    _requested_manifest,
)
from .project_io import SIDECAR, Version, read_json, version


@dataclass(frozen=True)
class UncoveredProject:
    """只读背景源及整毫秒半开区间。解码前和返回结果前均须调用 check()。"""

    track_id: str
    audio: Path
    sample_rate: int
    frames: int
    channels: int
    gaps: tuple[tuple[int, int], ...]
    check: Callable[[], None] = field(repr=False, compare=False)


def _identifier(value: object, name: str) -> str:
    identifier = _text(value, name)
    if "\0" in identifier:
        raise BvrError(f"{name} 不能含 NUL")
    return identifier


def _gaps(
    occupied: list[tuple[int, int]], duration: int
) -> tuple[tuple[int, int], ...]:
    gaps = []
    cursor = 0
    for start, end in sorted(occupied):
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        gaps.append((cursor, duration))
    return tuple(gaps)


def _reject_sidecar(path: Path) -> None:
    # 在大小写不敏感卷上也保留字幕文件名。无需为此探测既有字幕。
    if path.name.rstrip(" .").casefold() == SIDECAR:
        raise BvrError("不能用已有字幕作为背景复核的工程或音频")


def _wave(root: Path, file: str, *, background: bool) -> tuple[Path, Version]:
    _reject_sidecar(Path(file))
    path = _audio_path(root, file)
    _reject_sidecar(path)
    # 背景是唯一会被解码的文件，额外拒绝可能隐藏其他录音的硬链接。
    state = version(path, output=background)
    if state is None:
        raise AudioLoadError(f"找不到工程音频：{file}")
    return path, state


def _clock(path: Path, data: dict) -> tuple[int, int, int]:
    try:
        info = sf.info(path)
    except (sf.SoundFileError, ValueError, OSError) as exc:
        raise AudioLoadError(f"无法读取工程音频：{path}") from exc
    if info.format not in ("WAV", "WAVEX", "RF64") or info.frames <= 0:
        raise AudioLoadError(f"工程需要非空的 WAV 音频：{path}")
    rate = _sample_rate(data.get("sample_rate", 0))
    channels = data.get("channels")
    if (
        type(channels) is not int
        or channels != info.channels
        or rate != info.samplerate
        or _duration(data) != round(info.frames / rate * 1000)
    ):
        raise BvrError(f"工程时钟或声道数与 WAV 不一致：{path}")
    return rate, info.frames, channels


def uncovered_project(project: Path | str) -> UncoveredProject:
    """按原工程时钟取补集，保留原路径与物理文件的绑定，不访问字幕输出。"""
    if not issubclass(type(project), (str, Path)):
        raise BvrError("背景复核需要工程路径")
    try:
        return _read_project(project)
    except (OSError, ValueError, RecursionError) as exc:
        raise BvrError(f"无法读取背景复核工程：{project}") from exc


def _read_project(project: Path | str) -> UncoveredProject:
    _reject_sidecar(Path(project))
    requested = _requested_manifest(project)
    if requested.name != "timeline.json":
        raise BvrError("请选择工程目录或原始 timeline.json")
    root, root_state = _project_root(requested.parent)
    manifest = root / requested.name
    original = version(manifest)
    if original is None:
        raise BvrError(f"找不到工程清单：{manifest}")
    timeline = read_json(manifest)
    tracks = timeline.get("tracks")
    if (
        timeline.get("schema_version") != "bvr.timeline.v1"
        or not isinstance(tracks, list)
        or not isinstance(timeline.get("metadata", {}), dict)
    ):
        raise BvrError("背景复核需要 bvr.timeline.v1 工程")

    files: list[tuple[str, bool, Path, Version]] = []

    def bind(name: str, *, background: bool = False) -> tuple[Path, Version]:
        audio, state = _wave(root, name, background=background)
        files.append((name, background, audio, state))
        return audio, state

    master, master_version = bind(_text(timeline.get("master_file"), "master_file"))
    rate, frames, _ = _clock(master, timeline)
    duration = timeline["duration_ms"]
    has_master = False
    residual = None
    occupied: list[tuple[int, int]] = []
    ids: set[str] = set()
    identities: set[tuple[int, int]] = set()
    for track in tracks:
        if not isinstance(track, dict):
            raise BvrError("工程轨道信息无效")
        key = _identifier(track.get("track_id"), "track_id")
        if track.get("speaker_id") is not None:
            _identifier(track["speaker_id"], "speaker_id")
        kind = TrackKind(track.get("kind"))
        if key in ids or kind == TrackKind.UNKNOWN:
            raise BvrError(f"无效或重复的工程轨道：{key}")
        ids.add(key)
        audio, state = bind(
            _text(track.get("file"), "file"), background=kind == TrackKind.BACKGROUND
        )
        identity = state[:2]
        if identity in identities:
            raise BvrError(f"工程轨道共用同一录音：{key}")
        identities.add(identity)
        sr, count, channels = _clock(audio, track)
        if (sr, count) != (rate, frames):
            raise BvrError(f"轨道与母带未逐采样对齐：{key}")
        mode = track.get("render_mode")
        if kind == TrackKind.MASTER:
            if has_master or mode != "original_master" or state != master_version:
                raise BvrError("工程母带轨与 master_file 不一致")
            has_master = True
        elif kind == TrackKind.BACKGROUND:
            # 背景 clips 标注环境事件，不限定整长残差中可复核的时段。
            if residual is not None or mode != "residual_mix" or channels not in (1, 2):
                raise BvrError("背景复核仅支持唯一的单声道或双声道 residual_mix")
            if track.get("speaker_id") is not None:
                raise BvrError("背景残差不应关联说话人")
            residual = (key, audio, channels)
        elif mode not in ("separated_stem", "region_slice"):
            raise BvrError(f"工程轨道的渲染方式无效：{key}")
        elif kind in (TrackKind.SPEECH, TrackKind.MUSIC_VOCALS):
            clips = _read_clips(track, duration)
            if clips is None:
                occupied.append((0, duration))
            else:
                occupied.extend((clip.start_ms, clip.end_ms) for clip in clips)
    if not has_master or residual is None:
        raise BvrError("背景复核需要母带与独立的背景残差轨")

    def check() -> None:
        try:
            current, state = _project_root(requested.parent)
            if current != root or not os.path.samestat(state, root_state):
                raise BvrError("背景复核期间工程目录已更改")
            if version(manifest) != original:
                raise BvrError("背景复核期间工程清单已更改")
            for name, background, path, before in files:
                if _wave(root, name, background=background) != (path, before):
                    raise BvrError(f"背景复核期间工程录音已更改：{name}")
        except (OSError, ValueError) as exc:
            raise BvrError("背景复核期间无法重新验证工程") from exc

    check()
    key, audio, channels = residual
    return UncoveredProject(
        key, audio, rate, frames, channels, _gaps(occupied, duration), check
    )
