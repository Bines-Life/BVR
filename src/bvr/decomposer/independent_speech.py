"""不信任旧 track 的身份，直接从可重复的源图像里认证真实语音喵。

对单个窗口做多次分离得到若干视图，挑出稳定出现的观测，再投影成语音
候选，并用互斥、身份不重复等条件筛掉不合格的组合。
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .activity_evidence import activity_window, checked_edges
from .context import _DecomposerContext
from .shift_consensus import one_dominant_stream, separation_views, stable_observations
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _speech_excerpts
from .types import _SpeechCandidate

# 写进候选 origins 的来源标记，上层据此判断来源可信度
ORIGIN = "sepformer:independent_dialogue"


def independent_window(
    engine: _DecomposerContext,
    x: np.ndarray,
    *,
    views: list[np.ndarray] | None = None,
    check_activity: bool = True,
) -> list[_SpeechCandidate] | None:
    """对单个窗口尝试 3→2→1 人的独立分离，返回第一条通过全部检查的结果喵。

    每个候选人数下枚举稳定观测组合，投影后逐条分析、做互斥检查、确认身份
    不重复；人数小于 3 时还会看看活动证据里是不是藏着更多人。
    """
    if views is None:
        views = separation_views(engine, x)
    if not views:
        return None
    match = engine._engine_config.match_threshold
    margin = engine.config.extraction_consistency_margin
    # 从多到少试探人数，先假设人多，能拆出互不重叠的才接受
    for count in range(min(3, engine.config.max_speakers), 0, -1):
        if count == 1:
            options = [[x[None, :]]] if one_dominant_stream(views, x) else []
        else:
            options = stable_observations(views, x, count, engine.sample_rate)
        for observations in options:
            signals = observations[0] if count == 1 else np.mean(observations, axis=0)
            candidates = []
            anchors = []
            sources = project_speech(x, list(signals), engine.sample_rate)
            for z in sources:
                c = engine._analyze_candidate(z, ORIGIN)
                if c is None:
                    break
                c = _restore_turn_edges(c, z, engine.sample_rate, engine.config.fade_ms)
                v = _speech_excerpts(engine, c)
                if v is None:
                    break
                rest = v.sum(axis=0) - v
                # 每条候选与自己之外的其它候选之和的相关必须够低，
                # 否则说明两条其实是同一个声音的重复
                if np.any(
                    np.sum(v * rest, axis=1) < match * np.linalg.norm(rest, axis=1)
                ):
                    break
                candidates.append(c)
                anchors.append(v)
            if len(candidates) != count or any(
                not _distinct_voices(a, b, match, margin)
                for a, b in combinations(anchors, 2)
            ):
                continue
            engine._assign_known_identities(candidates)
            known = [c.speaker_id for c in candidates if c.speaker_id]
            # 两条候选认成同一个已注册的人，说明拆重了
            if len(known) != len(set(known)):
                continue
            # 人数不足 3 时主动检查活动证据，若还能找到更多人就让那边接力
            if check_activity and count < 3:
                extra = activity_window(engine, x, views, count + 1)
                if extra is not None:
                    return extra
            return checked_edges(engine, x, sources, candidates, observations)
    return activity_window(engine, x, views, 2) if check_activity else None
