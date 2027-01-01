"""核对旧轨选区以外新增的声音，避免把另一个短暂发言者填入同一轨。"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..errors import BvrError
from ..separation.wideband import WidebandSeparator
from .shift_consensus import one_dominant_stream
from .sung_evidence import correlation
from .types import _SpeechCandidate

_SHORT = 160  # 16 kHz 的 10 ms


def _short_sums(values: np.ndarray) -> np.ndarray:
    """10 ms 窗逐样本滑动，避免弱插话恰好跨过检查格而被相邻强声掩盖。"""
    # 每个滑窗等于一块的后缀加下一块的前缀。避免相减两个长前缀，
    # 否则响亮峰值之后的短促弱声可能因浮点精度损失而归零。
    blocks = np.pad(values, (0, -len(values) % _SHORT)).reshape(-1, _SHORT)
    sums = np.cumsum(blocks[:, ::-1], axis=1, dtype=np.float64)[:, ::-1]
    sums[:-1, 1:] += np.cumsum(blocks[1:, :-1], axis=1, dtype=np.float64)
    return sums.ravel()[: max(0, len(values) - _SHORT + 1)]


def _wave(y: np.ndarray, shape: tuple[int, ...]) -> bool:
    return (
        isinstance(y, np.ndarray)
        and not np.ma.isMaskedArray(y)
        and y.shape == shape
        and y.dtype.kind == "f"
        # 拒绝非有限值以及足以让波形能量在 float64 中溢出的幅度。
        and bool(np.max(np.abs(y)) < np.sqrt(np.finfo(np.float64).max / y.size))
    )


def _windows(start: int, end: int, width: int) -> Iterator[slice]:
    """半重叠分窗。短片段整段检查，最后一窗贴合选区末端。"""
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
) -> tuple[list[slice], np.ndarray]:
    y = candidate.audio.astype(np.float64)
    power = np.square(y)
    # 使用工程选区确定增量，不让旧轨在选区外残留的非零底噪挡住复核。
    selected = _claimed(candidate, rate)
    added = selected & ~_claimed(old, rate)
    edges = np.diff(np.r_[False, added, False].astype(int))
    gaps = list(
        zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    )
    # 分别检查瞬态、音节和连续语音。各档沿用同窗长的峰功率门槛，
    # 防止短词与其余静音一起平均后被长窗忽略。
    spans: list[slice] = []
    short = np.empty(0, dtype=np.intp)
    for ms in (10, 80, 320):
        width = round(ms * rate / 1000)
        # 峰功率仍按照原来的半重叠参考窗计算，逐样本复核不提高门槛。
        peak = max(power[s].mean() for s in _windows(0, len(y), width))
        if not 0 < peak < np.inf:
            raise ValueError("缺少可用的候选语音")
        if np.any(power[~selected] > 1e-4 * peak):
            raise ValueError("候选语音超出声明片段")
        if ms == 10:
            short = np.flatnonzero(
                (_short_sums(added) == width)
                & (_short_sums(power) > 1e-4 * peak * width)
            )
        for start, end in gaps:
            if ms == 10 and end - start >= width:
                continue
            spans.extend(
                s
                for s in _windows(int(start), int(end), width)
                if power[s].mean() > 1e-4 * peak
            )
    return spans, short


def _weakest_spans(
    target: np.ndarray, main: np.ndarray, other: np.ndarray, starts: np.ndarray
) -> list[slice]:
    # one_dominant_stream 分别限制主槽幅度下界、副槽幅度上界、同向相关下界。
    # 逐样本计算三项相对值，将各自最弱的实窗交给原判据，减少重复范数计算。
    energy = _short_sums(target * target)[starts]
    primary = _short_sums(main * main)[starts]
    secondary = _short_sums(other * other)[starts]
    dot = _short_sums(main * target)[starts]
    if np.any(primary <= secondary):
        return []
    worst = (
        np.argmin(primary / energy),
        np.argmax(secondary / energy),
        np.argmin(dot / (np.sqrt(primary) * np.sqrt(energy))),
    )
    return [slice(i, i + _SHORT) for i in starts[list(worst)]]


def confirms_extensions(
    separator: WidebandSeparator | None,
    old: _SpeechCandidate,
    candidate: _SpeechCandidate,
    *,
    rate: int = 16000,
) -> bool:
    """只用本地双路分离器。在每个新增窗，复核全轨的主声源仍独占该窗。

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
    ):
        return False
    try:
        spans, short = _extensions(old, candidate, rate)
    except (ValueError, TypeError, OverflowError):
        return False
    if not spans and not short.size:
        return True
    if separator is None or not callable(getattr(separator, "separate_cached", None)):
        return False

    target = y.astype(np.float64)
    views = []
    for offset in (0, round(0.80 * rate)):
        padded = np.pad(y, (offset, offset // 2))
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
        if short.size:
            worst = _weakest_spans(target, view[lead], view[rival], short)
            if not worst:
                return False
            spans.extend(worst)
        views.append(view)
    return all(one_dominant_stream([v[:, s] for v in views], target[s]) for s in spans)
