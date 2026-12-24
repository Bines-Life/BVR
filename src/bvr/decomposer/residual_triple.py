"""试着做一次有验证的三路减法；绝不把分离器固定的槽位数当成说话人个数喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .independent_speech import independent_window
from .prompted_speech import prompted_dialogue
from .residual_witness import anchor_strength, corroborated
from .shift_consensus import separation_views
from .speech_projection import project_speech
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

# 依托 residual 验证出来的三路候选的来源标记
ORIGIN = "sepformer:verified_residual_triple"


def residual_triple(
    engine: _DecomposerContext,
    x: np.ndarray,
    raw: list[np.ndarray],
    guides: list[_SpeechCandidate],
    initial: list[_SpeechCandidate] | None,
):
    """从已有 anchor 出发做一次减除再分离，能凑出并验证三人就返回候选列表，否则 None 喵。"""
    rate = engine.sample_rate
    # 需要至少一个三路原始观测、允许 3 人以上、人数未固定、有 diarizer，
    # 且 guide 和 preliminary 候选都不到 3 个，时长限制在 [2, 8] 秒
    if (
        len(raw) < 3
        or engine.config.max_speakers < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
        or len(guides) > 2
        or len(initial or []) >= 3
        or not 2 * rate <= len(x) <= 8 * rate
    ):
        return None
    try:
        # 三路观测里任何一路都不能只是数值残渣（能量 <= 混音的 10%）
        if any(
            np.min(np.linalg.norm(v, axis=1)) <= 0.10 * np.linalg.norm(x) for v in raw
        ):
            return None
        views = [np.stack(project_speech(x, list(v), rate)) for v in raw]
        # 优先用已经导出的 guide，前提是它在每个原始观测里都能唯一解释某一路；
        # 当旧 track 本身是混音时，验证过的 preliminary 说话人也可以当 anchor。避免重复尝试同一个。
        seen: list[np.ndarray] = []
        for pool in (guides, initial or []):
            for score, g in sorted(
                ((anchor_strength(c.audio, views), c) for c in pool),
                key=lambda z: -z[0],
            ):
                # score <= 0 表示它在某个视图里没有唯一匹配，或者跟已试过的 anchor 太像
                if (
                    score <= 0
                    or not g.clips
                    or g.identity_ambiguous
                    or any(correlation(g.audio, a) > 0.97 for a in seen)
                ):
                    continue
                seen.append(g.audio)
                rem = x - g.audio
                rv = separation_views(engine, rem)
                # 先试独立分离，凑不出两路再用 prompted_dialogue 兜底
                parts = independent_window(engine, rem, views=rv)
                if parts is None or len(parts) < 2:
                    parts = prompted_dialogue(engine, rem, [], views=rv)
                if not parts or len(parts) != 2:
                    continue
                candidates = [g, *parts]
                signals = [c.audio for c in candidates]
                ids = [c.speaker_id for c in candidates if c.speaker_id]
                # 一次过完所有校验：身份不重复不模糊、三路能被原始观测佐证、
                # 角色都是 speech、activity 证据也确认
                if (
                    len(ids) != len(set(ids))
                    or any(c.identity_ambiguous for c in candidates)
                    or not corroborated(x, np.stack(signals), views, rate)
                    or not all(consistent_role(engine, z, "speech") for z in signals)
                    or not confirms_activity(engine, x, signals, candidates)
                ):
                    continue
                return [replace(c, origins=(*c.origins, ORIGIN)) for c in candidates]
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        # 任何数值/音频异常都当作这次尝试失败，不往外抛
        pass
    return None
