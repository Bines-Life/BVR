"""复用同一组带偏移的分离结果，给独立语音检查用喵。"""

from __future__ import annotations

import numpy as np

from .activity_evidence import activity_window
from .anchor_residual import anchored_three
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .independent_speech import independent_window
from .program_windows import independent_dialogue
from .prompted_speech import prompted_dialogue
from .residual_triple import residual_triple
from .residual_windows import retry_phrases
from .shift_consensus import separation_views
from .types import _SpeechCandidate


def direct_sources(
    engine: _DecomposerContext,
    x: np.ndarray,
    guides: list[_SpeechCandidate],
    minimum: int,
    *,
    allow_fragments: bool = False,
):
    """按音频长度选路线拿到直接分离结果，返回候选列表与 separation views 元组喵。"""
    views = None
    # 8 秒以内直接整段分离；超长音频交给分窗独立对话流程
    if len(x) <= _WINDOWED_SEPARATION_WINDOW_SECONDS * engine.sample_rate:
        views = separation_views(engine, x)
        stems = independent_window(engine, x, views=views, check_activity=False)
        # 两路不够时，尝试用已有引导者扩成三路
        if stems is None or len(stems) < 3:
            triple = anchored_three(engine, x, guides, views)
            if triple:
                return triple, views
    else:
        stems = independent_dialogue(
            engine, x, minimum=minimum, allow_pair=allow_fragments
        )
    # 优先追求原定人数；只有单独的归属检查才可能接受更少但独立核验过的 stem
    if stems is None or len(stems) < minimum:
        prompted = prompted_dialogue(engine, x, guides, views=views)
        if (
            not allow_fragments
            or len(stems or []) < 2
            or len(prompted or []) >= minimum
        ):
            stems = prompted
    if views is not None:
        extra = activity_window(
            engine, x, views, max(minimum, len(stems or []) + 1), guides
        )
        if extra is not None:
            stems = extra
    return (
        stems
        if stems is not None and len(stems) >= (2 if allow_fragments else minimum)
        else None
    ), views


def source_proposals(engine, x, guides, minimum, *, allow_fragments=False):
    """逐个产出候选提案；后面的渲染器否决了额外说话人时，普通提案仍会保留喵。"""
    previous, views = direct_sources(
        engine, x, guides, minimum, allow_fragments=allow_fragments
    )
    full = len(previous or []) >= 3
    if full:
        # 已经可用的三路结果不重做；调用方不要它时（比如丢了老句子）可以再要一份
        yield previous, views
    if len(guides) <= 2:
        initial = None if full else previous
        checked = (
            residual_triple(engine, x, views, guides, initial)
            if views is not None
            else retry_phrases(engine, x, guides, initial, source_proposals)
        )
        if checked:
            yield checked, views
    # 三路不成立时最后再兜底给出普通提案
    if not full:
        yield previous, views
