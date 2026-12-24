"""用 clip 标签判角色、用帧标签判重叠，再重试还没解决的对话喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .activity_evidence import activity_window
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .program_windows import checked_windows
from .role_context import ORIGIN
from .shift_consensus import separation_views
from .sung_evidence import scores
from .types import _SpeechCandidate


def contextual_dialogue(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    views: list[np.ndarray] | None,
) -> list[_SpeechCandidate] | None:
    """在带上下文约束的情况下重跑对话分离，成功就给结果打标记，失败返回 None 喵。"""
    diarizer = engine._diarizer
    # 没有 diarizer 或语义模型就做不了这套判断
    if diarizer is None or engine._semantic is None:
        return None

    def check(lo, hi):
        """检查 `[lo, hi)` 这一段是不是需要处理的对话，是就返回候选列表喵。"""
        x = mix[lo:hi]
        r = engine.sample_rate
        # 段长不足 2 秒不处理
        if len(x) < 2 * r:
            return None
        s = scores(engine, x)
        # 要求明显是说话（>=0.75）且几乎不含唱歌（<0.20）
        if s["speech"] < 0.75 or s["singing"] >= 0.20:
            return None
        data = diarizer.local_activity([normalize_level(x)], 0)
        if data is None:
            return None
        labels, _, hop = data
        # 真正发生重叠的时长不足 0.32 秒就没什么可拆的
        if (labels[0].sum(axis=1) >= 2).sum() * hop < 0.32:
            return None
        whole = lo == 0 and hi == len(mix)
        # 整段时复用外部给的 separation views，切片时才重新算
        observations = (
            views if whole and views is not None else separation_views(engine, x)
        )
        return activity_window(
            engine,
            x,
            observations,
            max(2, len(guides)) if whole else 2,
            guides if whole else None,
            contextual=True,
        )

    # 短音频一次处理，长音频按窗口切着检查
    result = (
        check(0, len(mix))
        if len(mix) <= engine.sample_rate * _WINDOWED_SEPARATION_WINDOW_SECONDS
        else checked_windows(engine, mix, check)
    )
    return (
        [replace(c, origins=(*c.origins, ORIGIN)) for c in result] if result else None
    )
