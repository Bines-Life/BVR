"""跨窗口把本地验证过的 dialogue 分量拼起来，才不假设盲分离的通道顺序喵。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..timeline import merge_intervals
from .consensus_alignment import match_overlap
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .independent_speech import independent_window
from .program_speakers import guided_window
from .types import _SpeechCandidate


def guided_dialogue(
    engine: _DecomposerContext, x: np.ndarray, guides: list[_SpeechCandidate]
) -> list[_SpeechCandidate] | None:
    """带 guide 的整段 dialogue 分离入口，交给 `_join` 按窗口分段处理喵。"""
    return _join(engine, x, guides)


def independent_dialogue(
    engine: _DecomposerContext,
    x: np.ndarray,
    *,
    minimum: int = 1,
    allow_pair: bool = False,
) -> list[_SpeechCandidate] | None:
    """不带 guide 独立分离 dialogue；结果不足 minimum 人或没凑够一对时返回 None 喵。"""
    stems = _join(engine, x, None)
    if stems is not None and len(stems) >= minimum:
        return stems
    # 说话人较短时可能几乎整个落在窗口边界上。对这种短录音用两侧完整上下文重试一次；
    # 第一次映射成功就保留，长录音不做第二遍遍历省时间。
    size = round(engine.sample_rate * _WINDOWED_SEPARATION_WINDOW_SECONDS)
    if size < len(x) <= 2 * size:
        other = _join(engine, x, None, full_context=True)
        if other is not None and (
            len(other) >= minimum
            or (allow_pair and len(other) >= 2 and len(stems or []) < 2)
        ):
            return other
    return stems if allow_pair and stems is not None and len(stems) >= 2 else None


def checked_windows(
    engine, x, separate: Callable[[int, int], list[_SpeechCandidate] | None]
):
    """把在两路对齐输入上都校验过的分离结果，按现有 overlap 分配逻辑拼接起来喵。"""
    return _join(engine, x, None, separate=separate)


def _join(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate] | None,
    *,
    full_context: bool = False,
    separate: Callable[[int, int], list[_SpeechCandidate] | None] | None = None,
) -> list[_SpeechCandidate] | None:
    """把整段波形切窗分离再交叠相加，返回合并后的候选列表；任何窗口校验失败返回 None 喵。"""
    rate = engine.sample_rate
    n = len(x)
    size = round(rate * _WINDOWED_SEPARATION_WINDOW_SECONDS)
    # 整段不超过一个窗口就一次处理完，不用走拼接那套
    if n <= size:
        if guides is None:
            return separate(0, n) if separate else independent_window(engine, x)
        single = guided_window(engine, x, guides)
        return list(single.values()) if single else None
    # 局部调用永远带上下文。要混合的是估计出来的信号本身，才不是模型在相邻窗口里
    # 那些飘忽不定的盲分离通道序号呢。
    margin = round(0.5 * rate)
    fade = round(0.025 * rate)
    # 每个窗口能推进 size - 2*margin，据此反推需要切几段
    count = ceil(n / (size - 2 * margin))
    out: dict[int, _SpeechCandidate] = {}
    clips: dict[int, list[tuple[float, float]]] = {}
    prev: dict[int, _SpeechCandidate] = {}
    prev_start = 0
    for lo, hi in pairwise(np.linspace(0, n, count + 1).round().astype(int)):
        start = max(0, lo - margin)
        end = min(n, hi + margin)
        if guides is None:
            # full_context 时把窗口居中并固定成整窗长度，保证两侧都有足够上下文
            if full_context:
                start = min(max(0, (lo + hi - size) // 2), n - size)
                end = start + size
            independent = (
                separate(start, end)
                if separate
                else independent_window(engine, x[start:end])
            )
            if not independent:
                return None
            block = (
                match_overlap(
                    prev,
                    independent,
                    start - prev_start,
                    engine._engine_config.match_threshold,
                )
                if prev
                else dict(enumerate(independent))
            )
            if block is not None:
                # 新冒出来的说话人只在上一块没有新增时才算合法；否则说明映射漂了
                if set(block) - set(prev) and set(out) != set(prev):
                    return None
                prev, prev_start = block, start
        else:
            # guide 模式：把 guide 波形也裁到同一窗口，再走 guided_window
            local = [replace(g, audio=g.audio[start:end]) for g in guides]
            block = guided_window(engine, x[start:end], local)
        if not block or (
            guides is None and len(set(out) | set(block)) > engine.config.max_speakers
        ):
            return None
        # 在窗口两侧各延 fade 个样本做线性交叠，避免拼接处出现咔哒声
        first = max(0, lo - fade)
        last = min(n, hi + fade)
        weight = np.ones(last - first, dtype="float32")
        ramp = np.linspace(0.0, 1.0, 2 * fade, dtype="float32")
        if lo > 0:
            weight[: 2 * fade] = ramp
        if hi < n:
            weight[-2 * fade :] = 1 - ramp
        for k, c in block.items():
            if k not in out:
                out[k] = replace(c, audio=np.zeros_like(x))
                clips[k] = []
            saved = out[k]
            # origins 只增不重复，保持出现顺序
            if c.origins != saved.origins:
                saved = out[k] = replace(
                    saved, origins=tuple(dict.fromkeys((*saved.origins, *c.origins)))
                )
            if (
                saved.speaker_id != c.speaker_id
                or saved.embedding @ c.embedding < engine._engine_config.match_threshold
            ):
                return None
            # 只把本窗口核心段（含 fade 边）加进全长缓冲
            saved.audio[first:last] += weight * c.audio[first - start : last - start]
            clips[k].extend(
                (
                    max(first / rate, s + start / rate),
                    min(last / rate, e + start / rate),
                )
                for s, e, _ in c.clips
            )
    result = []
    for k, c in sorted(out.items()):
        spans = merge_intervals(clips[k])
        # 独立模式下累计时长太短的 track 视为误检，整段结果作废
        if (
            guides is None
            and sum(e - s for s, e in spans) < engine.config.min_speaker_track_seconds
        ):
            return None
        result.append(replace(c, clips=tuple((s, e, c.confidence) for s, e in spans)))
    return result
