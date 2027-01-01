"""核对旧轨选区以外新增的声音，避免把另一个短暂发言者填入同一轨。"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..errors import BvrError
from ..separation.wideband import WidebandSeparator
from .shift_consensus import one_dominant_stream
from .sung_evidence import correlation
from .types import _SpeechCandidate


def _wave(y: np.ndarray, shape: tuple[int, ...]) -> bool:
    return (
        isinstance(y, np.ndarray)
        and not np.ma.isMaskedArray(y)
        and y.shape == shape
        and y.dtype.kind == "f"
        and bool(np.isfinite(y).all())
    )


def _windows(start: int, end: int, width: int) -> Iterator[slice]:
    """320ms 半重叠。短片段整段检查，最后一窗贴合选区末端。"""
    last = max(start, end - width)
    for i in range(start, last, width // 2):
        yield slice(i, i + width)
    yield slice(last, end)


def _claimed(track: _SpeechCandidate, rate: int) -> np.ndarray:
    selected = np.zeros(len(track.audio), dtype=bool)
    if not track.clips:
        raise ValueError("缺少语音片段")
    for start, end, _ in track.clips:
        if (
            not all(
                isinstance(t, (float, int, np.floating, np.integer))
                and not isinstance(t, (bool, np.timedelta64))
                for t in (start, end)
            )
            or not 0 <= start < end <= len(selected) / rate
        ):
            raise ValueError("无效的语音片段")
        left, right = round(float(start) * rate), round(float(end) * rate)
        if left >= right:
            raise ValueError("空语音片段")
        selected[left:right] = True
    return selected


def _extensions(
    old: _SpeechCandidate, candidate: _SpeechCandidate, rate: int
) -> list[slice]:
    y = candidate.audio.astype(np.float64)
    width = round(0.32 * rate)
    power = np.square(y)
    peak = max(power[s].mean() for s in _windows(0, len(y), width))
    if not 0 < peak < np.inf:
        raise ValueError("缺少可用的候选语音")
    # 使用工程选区确定增量，不让旧轨在选区外残留的非零底噪挡住复核。
    added = _claimed(candidate, rate)
    if np.any(power[~added] > 1e-4 * peak):
        raise ValueError("候选语音超出声明片段")
    added &= ~_claimed(old, rate)
    edges = np.diff(np.r_[False, added, False].astype(int))
    return [
        s
        for start, end in zip(
            np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True
        )
        for s in _windows(int(start), int(end), width)
        if power[s].mean() > 1e-4 * peak
    ]


def confirms_extensions(
    separator: WidebandSeparator | None,
    old: _SpeechCandidate,
    candidate: _SpeechCandidate,
    *,
    residual: np.ndarray | None = None,
    rate: int = 16000,
) -> bool:
    """只用本地双路分离器。在每个新增窗，复核全轨的主声源仍独占该窗。

    传入最终残差时，在原候选和加回残差的两个上下文中都须得到支持。
    无实质新增时不运行模型。原轨保留和说话人身份由调用方另行核验。
    """
    y = candidate.audio
    if (
        rate != 16000
        or not isinstance(y, np.ndarray)
        or y.ndim != 1
        or not len(y)
        or not _wave(y, y.shape)
        or not _wave(old.audio, y.shape)
        or (residual is not None and not _wave(residual, y.shape))
    ):
        return False
    try:
        spans = _extensions(old, candidate, rate)
    except (ValueError, TypeError, OverflowError):
        return False
    if not spans:
        return True
    if separator is None or not callable(getattr(separator, "separate_cached", None)):
        return False

    target = y.astype(np.float64)
    views = []
    for signal in (y,) if residual is None else (y, y + residual):
        if not np.isfinite(signal).all():
            return False
        for offset in (0, round(0.80 * rate)):
            padded = np.pad(signal, (offset, offset // 2))
            try:
                pair = separator.separate_cached(padded)
            except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
                return False
            if pair is None or not _wave(pair, (2, len(padded))):
                return False
            view = pair[:, offset : offset + len(y)].astype(np.float64)
            levels = np.linalg.norm(view, axis=1)
            lead = int(np.argmax(levels))
            rival = 1 - lead
            score = correlation(target, view[lead])
            competitor = correlation(target, view[rival])
            if (
                levels[lead] <= levels[rival]
                or score <= max(0, competitor)
                or np.isclose(score, competitor)
                or any(
                    np.linalg.norm(view[lead, s]) <= np.linalg.norm(view[rival, s])
                    for s in spans
                )
            ):
                return False
            views.append(view)
    return all(one_dominant_stream([v[:, s] for v in views], target[s]) for s in spans)
