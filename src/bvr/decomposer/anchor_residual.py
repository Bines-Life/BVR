"""留出一个已知波形做锚点，再核对其余两个，用这种方式验证三路分解方案喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .context import _DecomposerContext
from .independent_speech import independent_window
from .prompted_speech import matches_held_out, prompted_dialogue
from .shift_consensus import separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_validation import _distinct_voices, _speech_excerpts
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 锚点核验后附加到来源链上的标记
ANCHOR_CHECK = "residual_checked_against_three_way_mixture"


def anchored_three(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    views: list[np.ndarray],
) -> list[_SpeechCandidate] | None:
    """已有一路结果时尝试扩展成三路并交叉验证，不成功就返回 None 喵。"""
    r = engine.sample_rate
    # 只接受「原有恰好一路、允许三说话人、音频在 2～8 秒之间」的情形
    if len(old) != 1 or engine.config.max_speakers < 3 or not 2 * r <= len(x) <= 8 * r:
        return None
    g = old[0]
    options = stable_groups(views, x, 3, r)
    if not options:
        return None
    signals = project_speech(x, list(options[0]), r)
    aff = np.array([correlation(g.audio, z) for z in signals])
    j = int(np.argmax(aff))
    others = [v for k, v in enumerate(signals) if k != j]
    # 锚点必须与其中一路高度吻合、与另外两路几乎无关，且波形本身也够接近
    if (
        aff[j] < 0.95
        or any(abs(correlation(g.audio, v)) > 0.13 for v in others)
        or np.linalg.norm(signals[j] - g.audio) > 0.28 * np.linalg.norm(signals[j])
    ):
        return None
    # 把锚点减掉，在残差上单独再拆出剩下的两路
    rem = x - g.audio
    remaining_views = separation_views(engine, rem)
    pair = independent_window(engine, rem, views=remaining_views)
    if not pair or len(pair) != 2:
        pair = prompted_dialogue(engine, rem, [], views=remaining_views)
    if not pair or len(pair) != 2:
        return None
    # 第二遍拆出的两路必须复现原来混音里另外两个图像，顺序可以互换
    if not any(
        all(correlation(c.audio, z) > 0.93 for c, z in zip(pair, order, strict=True))
        for order in (others, others[::-1])
    ):
        return None
    v = _speech_excerpts(engine, g)
    for i, c in enumerate(pair):
        # 子说话人的身份不能和锚点撞车
        if g.speaker_id and c.speaker_id == g.speaker_id:
            return None
        w = _speech_excerpts(engine, c)
        if (
            v is not None
            and w is not None
            and _distinct_voices(
                v,
                w,
                engine._engine_config.match_threshold,
                engine.config.extraction_consistency_margin,
            )
        ):
            continue
        # 还要把锚点分别和每个子说话人核对；两个子说话人彼此不同，
        # 并不能证明它们都和锚点不同
        observed = x - pair[1 - i].audio
        zs = [g.audio, c.audio]
        if not (
            matches_held_out(engine, observed, zs, g, 0, True)
            and matches_held_out(engine, observed, zs, c, 1, False)
        ):
            return None
    return [
        g,
        *(replace(c, origins=(*c.origins, ANCHOR_CHECK)) for c in pair),
    ]
