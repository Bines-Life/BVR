"""独立验证过的 fragment group 共用的证据收集与渲染逻辑喵。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..timeline import merge_intervals
from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .fragment_evidence import complementary
from .remix_partition import partition
from .role_context import contextual_speech
from .shift_consensus import stable_observations
from .speech_projection import project_speech
from .sung_evidence import consistent_role
from .types import _SpeechCandidate

# 经过 fragment remix 验证后的候选来源标记
ORIGIN = "mono:verified_fragment_remix"


@dataclass
class VerifiedGroups:
    """一组验证通过的 fragment 分组数据：原始片段、各自波形、求和结果、区间以及两个模型的参考视图喵。"""

    pieces: list[list[_SpeechCandidate]]
    previous: np.ndarray
    sums: np.ndarray
    clips: list[list[tuple[float, float]]]
    narrow: np.ndarray
    wide: np.ndarray


def group_sources(
    engine: _DecomposerContext, mix, old, views, count
) -> VerifiedGroups | None:
    """尝试把旧候选重新分成 count 组并验证所有观察视图给出一致归属，成功才返回 `VerifiedGroups` 喵。"""
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    # 一串前置条件：要有可用的 wideband witness、16 kHz、轨数在 (count, 6]、
    # 时长在 [2, 8] 秒、人数上限够、身份不模糊、并且有 diarizer
    if (
        witness is None
        or not witness.available
        or rate != 16000
        or not count < len(old) <= 6
        or not 2 * rate <= len(mix) <= 8 * rate
        or engine.config.max_speakers < count
        or any(c.identity_ambiguous for c in old)
        or engine._diarizer is None
    ):
        return None
    # 两人假设下如果三路稳定观测成立，说明其实有三个人，不该按两人处理
    if count == 2 and stable_observations(views, mix, 3, rate):
        return None
    options = stable_observations(views, mix, count, rate)
    if not options:
        return None
    tracks = np.stack([c.audio for c in old])
    images = []
    labels = None
    # 不同的稳定划分不能给出不同的归属。只平均第一组内部已对齐的结果，别平均独立排列。
    for j, option in enumerate(options):
        for observation in option:
            image = np.stack(project_speech(mix, list(observation), rate))
            vote = partition(tracks, image, count)
            # 任何一次划分失败或跟之前不一致就整体放弃
            if vote is None or (labels is not None and vote != labels):
                return None
            labels = vote
            if j == 0:
                images.append(image)
    raw = witness.separate(mix)
    # wideband 独立分离的结果也必须支持同一套归属，否则不信
    if labels is None or raw is None or partition(tracks, raw, count) != labels:
        return None
    pieces = [
        [c for c, k in zip(old, labels, strict=True) if k == i] for i in range(count)
    ]
    sums = np.stack([np.sum([c.audio for c in g], axis=0) for g in pieces])
    # 单例组不需要 clips，只有多片段合并的组才记录 spans 供后续补残差用
    spans = [
        merge_intervals([(a, b) for c in g for a, b, _ in c.clips])
        if len(g) > 1
        else []
        for g in pieces
    ]
    return VerifiedGroups(pieces, tracks, sums, spans, np.mean(images, axis=0), raw)


def checked_render(engine, mix, sources, signals, conserve=complementary):
    """对重混后的每组信号做角色、守恒和身份校验，返回 (候选列表, 新残差) 或 None 喵。"""
    result = []
    for group, y, clips in zip(sources.pieces, signals, sources.clips, strict=True):
        # 每组都得听起来还是 speech，否则整批作废
        if not (consistent_role(engine, y, "speech") or contextual_speech(engine, y)):
            return None
        # 单例组原样保留，不动它的音频和元数据
        if len(group) == 1:
            result.append(group[0])
            continue
        if not conserve([g.audio for g in group], y, engine.sample_rate):
            return None
        c = engine._analyze_candidate(y, ORIGIN)
        if c is None:
            return None
        engine._assign_known_identities([c])
        # 新候选身份模糊，或者跟组里某个已识别成员的 speaker_id 冲突，都不要
        if c.identity_ambiguous or any(
            g.speaker_id and c.speaker_id != g.speaker_id for g in group
        ):
            return None
        # 只有已有的 speech clip 才允许重组。完整的单例保留原始采样、clip 元数据和 gallery 身份。
        origins = tuple(dict.fromkeys(o for g in [*group, c] for o in g.origins))
        result.append(
            replace(
                c,
                audio=y,
                clips=tuple((a, b, c.confidence) for a, b in clips),
                origins=origins,
            )
        )
    known = [c.speaker_id for c in result if c.speaker_id]
    # 已知身份不能重复，并且 activity 证据也要确认这些信号站得住
    if len(known) != len(set(known)) or not confirms_activity(
        engine, mix, list(signals), result
    ):
        return None
    return result, mix - signals.sum(axis=0)
