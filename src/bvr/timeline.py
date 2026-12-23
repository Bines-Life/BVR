"""Timeline project model and interval helpers for multitrack audio decomposition."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any


class TrackKind(str, Enum):
    MASTER = "master"
    SPEECH = "speech"
    BACKGROUND = "background"
    MUSIC = "music"
    MUSIC_VOCALS = "music_vocals"
    ANIMAL = "animal"
    ENVIRONMENT = "environment"
    UNKNOWN = "unknown"


class RenderMode(str, Enum):
    ORIGINAL_MASTER = "original_master"
    SEPARATED_STEM = "separated_stem"
    RESIDUAL_MIX = "residual_mix"
    REGION_SLICE = "region_slice"


@dataclass(frozen=True)
class TimelineClip:
    start_ms: int
    end_ms: int
    labels: tuple[str, ...] = ()
    confidence: float = 1.0
    note: str = ""


@dataclass(frozen=True)
class TimedToken:
    text: str
    time_ms: int


@dataclass(frozen=True)
class Utterance:
    track_id: str
    speaker_id: str | None
    start_ms: int
    end_ms: int
    text: str
    language: str | None
    tokens: tuple[TimedToken, ...]

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class Track:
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
        payload = _jsonable(asdict(self))
        for track in payload["tracks"]:
            if track["utterances"] is None:
                del track["utterances"]
        return payload


def _jsonable(value: Any) -> Any:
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
    ordered = sorted(
        (float(start), float(end)) for start, end in intervals if end > start
    )
    merged: list[list[float]] = []
    for start, end in ordered:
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
