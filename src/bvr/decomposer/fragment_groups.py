"""只有在每条现有轨道都能找到唯一归属时，才把碎片化的说话人重新拼起来喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .context import _DecomposerContext
from .fragment_evidence import complementary, same_talker, single_voices
from .guide_coverage import accounted_speech
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "mono:fragment_reassembly"


def owners(
    old: list[_SpeechCandidate], proposed: list[_SpeechCandidate]
) -> list[int] | None:
    """给每条旧轨道找出它归属的新候选下标，返回与 old 等长的列表；有歧义就返回 None喵。"""
    # 新候选数必须严格少于旧轨道数、且至少 2 条，否则不是「合并碎片」的场景。
    if not 2 <= len(proposed) < len(old):
        return None
    result = []
    for g in old:
        affinity = [correlation(g.audio, c.audio) for c in proposed]
        i = int(np.argmax(affinity))
        rival = max(abs(v) for j, v in enumerate(affinity) if j != i)
        # 最高相关 >= 0.25、领先次高至少 0.15、身份不冲突、两边都不模糊，缺一不可。
        if (
            affinity[i] < 0.25
            or affinity[i] - rival < 0.15
            or (g.speaker_id is not None and g.speaker_id != proposed[i].speaker_id)
            or g.identity_ambiguous
            or proposed[i].identity_ambiguous
        ):
            return None
        result.append(i)
    known = [c.speaker_id for c in proposed if c.speaker_id is not None]
    # 新候选的已知身份不能重复，而且每条新候选都必须被旧轨道覆盖到。
    if len(known) != len(set(known)) or len(set(result)) != len(proposed):
        return None
    return result


def reassemble(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    proposed: list[_SpeechCandidate],
    old_ratio: float,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """尝试用 proposed 合并旧的碎片轨道，成功返回 (结果列表, 残差)，否则 None喵。"""
    assignment = owners(old, proposed)
    if assignment is None:
        return None
    rate = engine.sample_rate
    signals = [c.audio for c in proposed]
    zero = np.zeros_like(x)
    norm = float(np.linalg.norm(x))
    rem = x - sum(signals, start=zero)
    # 残差不能超过 min(20%, 旧残差比例 + 1%)，否则合并吃掉太多东西了。
    if np.linalg.norm(rem) > min(0.20, old_ratio + 0.01) * norm:
        return None
    groups = [
        [g for k, g in zip(assignment, old, strict=True) if k == i]
        for i in range(len(proposed))
    ]
    tight = []
    for c, group in zip(proposed, groups, strict=True):
        pieces = [g.audio for g in group]
        # 同一组的旧片段相加后要和对应的新候选高度相关。
        if correlation(sum(pieces, start=zero), c.audio) < 0.88:
            return None
        exact = len(group) > 1 and complementary(pieces, c.audio, rate)
        # 不是精确互补的话，至少要能解释这些旧片段。
        if not exact and not accounted_speech(group, [c], zero, zero, rate):
            return None
        tight.append(exact)
    rivals = [
        _embed_engine_bounded(engine, normalize_level(s), rate) for s in signals
    ]
    result = []
    for i in dict.fromkeys(assignment):
        c, group = proposed[i], groups[i]
        if len(group) > 1:
            # 多条碎片拼成一条时，所有碎片必须通过目标说话人匹配，被判定为同一个人。
            if not same_talker(
                engine,
                [g.audio for g in group],
                c.audio,
                [r for j, r in enumerate(rivals) if i != j],
                tight[i],
            ):
                return None
        else:
            g = group[0]
            kept = rem + c.audio - g.audio
            # 单对单时，如果身份一致、相关 > 0.955、与其他轨道都不相关，
            # 且残差没有变大，就保留旧轨道原样，别平白改动波形。
            if (
                g.speaker_id == c.speaker_id
                and correlation(g.audio, c.audio) > 0.955
                and all(
                    abs(correlation(g.audio, s)) < 0.13
                    for j, s in enumerate(signals)
                    if i != j
                )
                and np.linalg.norm(kept) <= min(0.12, old_ratio + 0.01) * norm
            ):
                c, rem = g, kept
        result.append(replace(c, origins=(*c.origins, ORIGIN)))
    # 最后每条输出轨道在 diarizer 眼里都只能是一个人。
    if not single_voices(engine, [c.audio for c in result]):
        return None
    return result, rem
