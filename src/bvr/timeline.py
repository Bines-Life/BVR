"""多轨音频分解的时间轴工程模型与区间辅助函数喵。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any


class TrackKind(str, Enum):
    """时间轴轨道的类别枚举，值会原样写进导出 JSON喵。"""

    MASTER = "master"
    SPEECH = "speech"
    BACKGROUND = "background"
    MUSIC = "music"
    MUSIC_VOCALS = "music_vocals"
    ANIMAL = "animal"
    ENVIRONMENT = "environment"
    UNKNOWN = "unknown"


class RenderMode(str, Enum):
    """导出轨道时采用的渲染/拼接方式喵。"""

    ORIGINAL_MASTER = "original_master"
    SEPARATED_STEM = "separated_stem"
    RESIDUAL_MIX = "residual_mix"
    REGION_SLICE = "region_slice"


@dataclass(frozen=True)
class TimelineClip:
    """轨道上的一段标注片段，时间单位为毫秒喵。"""

    start_ms: int
    end_ms: int
    labels: tuple[str, ...] = ()
    confidence: float = 1.0
    note: str = ""


@dataclass(frozen=True)
class TimedToken:
    """带时间戳的单个转写 token（毫秒）喵。"""

    text: str
    time_ms: int


@dataclass(frozen=True)
class Utterance:
    """一条带起止时间、说话人和 token 的转写语句喵。"""

    track_id: str
    speaker_id: str | None
    start_ms: int
    end_ms: int
    text: str
    language: str | None
    tokens: tuple[TimedToken, ...]

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典，枚举与嵌套 dataclass 都会展开喵。"""
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class Track:
    """时间轴里的一条导出轨道及其置信度、电平与转写信息喵。"""

    track_id: str
    kind: TrackKind
    label: str
    file: str
    sample_rate: int
    channels: int
    duration_ms: int
    render_mode: RenderMode
    clips: tuple[TimelineClip, ...]
    speaker_id: str | None = None
    display_name: str | None = None
    confidence: float = 1.0
    identity_score: float | None = None
    rms_dbfs: float | None = None
    peak_dbfs: float | None = None
    models: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    utterances: tuple[Utterance, ...] | None = None


@dataclass(frozen=True)
class TimelineProject:
    """整个时间轴工程的顶层结构，``schema_version`` 用于格式兼容喵。"""

    schema_version: str = "bvr.timeline.v1"
    created_at: str = ""
    source_name: str = ""
    duration_ms: int = 0
    sample_rate: int = 48000
    channels: int = 1
    master_file: str = "master.wav"
    tracks: tuple[Track, ...] = ()
    warnings: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    processing_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转成导出字典；轨道没有转写时直接省略 ``utterances`` 键喵。"""
        payload = _jsonable(asdict(self))
        for track in payload["tracks"]:
            if track["utterances"] is None:
                del track["utterances"]
        return payload


def _jsonable(value: Any) -> Any:
    """递归把 Enum、dataclass、字典和序列转成 JSON 友好的普通结构喵。"""
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def merge_intervals(
    intervals: Iterable[tuple[float, float]],
    *,
    max_gap_seconds: float = 0.0,
    min_duration_seconds: float = 0.0,
) -> list[tuple[float, float]]:
    """合并重叠或间隔不超过 ``max_gap_seconds`` 的区间，并过滤过短结果喵。

    时间为空或倒置（``end <= start``）的区间会被直接丢弃；排序后线性扫描合并。
    """
    ordered = sorted(
        (float(start), float(end)) for start, end in intervals if end > start
    )
    merged: list[list[float]] = []
    for start, end in ordered:
        # 起点落在上一段结尾的 max_gap 范围内（含正好相接）就并入上一段。
        if not merged or start > merged[-1][1] + max_gap_seconds:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [
        (start, end) for start, end in merged if end - start >= min_duration_seconds
    ]


def intervals_in_seconds(
    samples: int, segments: Iterable[Any], sample_rate: int
) -> list[tuple[float, float]]:
    """把带 ``start_sample``/``end_sample`` 的片段换算成秒，并夹在音频时长内喵。"""
    return [
        (
            max(0.0, float(getattr(segment, "start_sample", 0)) / sample_rate),
            min(
                samples / sample_rate,
                float(getattr(segment, "end_sample", 0)) / sample_rate,
            ),
        )
        for segment in segments
    ]
