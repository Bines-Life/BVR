"""给 AudioSet tagger 留够上下文，再检查重叠区域里的 speech 喵。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .context import _DecomposerContext
from .sung_evidence import consistent_role, scores

# 经过 AudioSet 上下文检查确认的对话来源标记
ORIGIN = "audioset:context_checked_dialogue"


def contextual_speech(
    engine: _DecomposerContext,
    audio: np.ndarray,
    *,
    score: Callable[[_DecomposerContext, np.ndarray], dict[str, float]] | None = None,
) -> bool:
    """带上下文地多次打分，确认整段是 speech、没有藏着唱歌或别的类别喵。"""
    if score is None:
        score = scores
    rate, n = engine.sample_rate, len(audio)
    # 不到 2 秒连一个上下文窗口都凑不出来，直接判否
    if n < 2 * rate:
        return False
    # 窗口长 2～3 秒，并取全长的 75%，即上下文占三成左右
    width = min(n, max(2 * rate, min(3 * rate, round(0.75 * n))))
    starts = (
        np.linspace(0, n - width, 1 + int(np.ceil((n - width) / (width / 2))))
        .round()
        .astype(int)
    )
    # 保留录音本身的时间（包括停顿）。两侧加了上下文以后，speech 必须在每一段都赢，
    # 而不是平均赢就可以。
    for a, b in dict.fromkeys([(0, n), *((int(i), int(i) + width) for i in starts)]):
        s = score(engine, audio[a:b])
        # speech 至少 0.78、singing 低于 0.18，其他类别也不能追到 speech - 0.30 以内
        if (
            s["speech"] < 0.78
            or s["singing"] >= 0.18
            or max(s["music"], s["animal"], s["environment"]) > s["speech"] - 0.30
        ):
            return False
    # 别让较长的 speech 上下文把中间一小段切去唱歌给盖住了
    for chunk in np.array_split(audio, max(2, round(n / (2 * rate)))):
        s = score(engine, chunk)
        if s["singing"] >= 0.35 and s["singing"] >= s["speech"] - 0.10:
            return False
    return True


def speech_role(
    engine: _DecomposerContext, audio: np.ndarray, *, contextual: bool
) -> bool:
    """判断 audio 是不是 speech：contextual 为真走上下文版检查，否则走普通的 consistent_role 喵。"""
    if contextual:
        return contextual_speech(engine, audio)
    return consistent_role(engine, audio, "speech")
