"""用独立的帧级重叠判定，来核对稳定分离出来的波形靠不靠谱喵。"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from ..separation.pair_activity import valid_pair_activity
from .activity_edges import propose_edges
from .activity_identity import (
    holds_identity,
    retained_voice_with_interjection,
    valid_embedding,
)
from .context import _DecomposerContext
from .residual_witness import explains_mixture
from .role_context import contextual_speech, speech_role
from .shift_consensus import stable_observations
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _simultaneous
from .types import _SpeechCandidate

# 活度校验通过后的来源标记
ORIGIN = "sepformer:activity_checked"


def _supports_sources(labels: np.ndarray, hop: float, count: int) -> bool:
    """检查帧级标签是否支持当前候选数，返回是否成立的布尔值喵。"""
    # 槽位编号只在各自输入内有效，跨输入要比时间而不是比槽位下标。
    # 同一输出里若出现第二个反复出现的槽位就直接否决，哪怕两把声音在这轨上
    # 交替出现、从不重叠也一样。
    if labels.shape[2] < 2:
        return False
    original = labels[0].sum(axis=1) >= 2
    singles = []
    for row in labels[1 : count + 1]:
        duration = np.sort(row.sum(axis=0) * hop)
        # 主槽位要够长，次槽位占比要够小，否则说明这一路混进了两个人
        if duration[-1] < 0.6 or duration[-2] > max(0.10, 0.04 * duration[-1]):
            return False
        singles.append(row.sum(axis=1) == 1)
    for k, (i, j) in enumerate(combinations(range(count), 2)):
        # powerset 模型支持两个并发局部槽位；候选有三个时要成对听，
        # 既听「两者」也听「两者加上第三者的合集」
        pair = original if count == 2 else labels[1 + count + k].sum(axis=1) >= 2
        together = singles[i] & singles[j]
        evidence = pair & together & original
        # 共同活跃的重叠证据既要够长（>=0.32s），也要占够比例（>=70%）
        if evidence.sum() * hop < 0.32 or evidence.sum() < 0.70 * together.sum():
            return False
    return True


def activity_window(
    engine: _DecomposerContext,
    x: np.ndarray,
    views: list[np.ndarray],
    minimum: int,
    guides: list[_SpeechCandidate] | None = None,
    *,
    contextual: bool = False,
) -> list[_SpeechCandidate] | None:
    """带兜底的活度校验入口：成功返回候选列表，推理异常时返回 None 喵。"""
    # 这个校验器可能在别的路径已经找到可用结果之后才跑，
    # 局部推理失败绝不能把之前那批 stem 丢掉
    try:
        return _supported_candidates(engine, x, views, minimum, guides, contextual)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None


def _supported_candidates(
    engine: _DecomposerContext,
    x: np.ndarray,
    views: list[np.ndarray],
    minimum: int,
    guides: list[_SpeechCandidate] | None,
    contextual: bool,
) -> list[_SpeechCandidate] | None:
    """按说话人数从多到少尝试，返回第一组通过全部活度校验的候选喵。"""
    diarizer = getattr(engine, "_diarizer", None)
    rate = engine.sample_rate
    # 没加载 diarizer 或音频太短，就别白费力气了
    if diarizer is None or not views or len(x) < 2 * rate:
        return None
    for count in range(min(3, engine.config.max_speakers), max(2, minimum) - 1, -1):
        options = stable_observations(views, x, count, rate)
        for observations in options:
            images = np.mean(observations, axis=0)
            sources = project_speech(x, list(images), rate)
            pairs = list(combinations(range(count), 2))
            # 任意两轨之间必须都满足同时性，否则这组分解不可信
            if not all(_simultaneous(sources[i], sources[j], rate) for i, j in pairs):
                continue
            candidates = []
            for source in sources:
                c = engine._analyze_candidate(source, ORIGIN)
                if c is None or not speech_role(engine, source, contextual=contextual):
                    break
                candidates.append(
                    _restore_turn_edges(c, source, rate, engine.config.fade_ms)
                )
            # 只要有一路不满足，整组作废
            if len(candidates) != count:
                continue
            if confirms_activity(engine, x, sources, candidates, guides):
                engine._assign_known_identities(candidates)
                known = [c.speaker_id for c in candidates if c.speaker_id]
                # 已确认身份不能重复，重复就说明身份分配翻车了
                if len(known) != len(set(known)):
                    continue
                result = checked_edges(
                    engine,
                    x,
                    sources,
                    candidates,
                    observations,
                    guides,
                    contextual=contextual,
                )
                if contextual and not _rendered_group(
                    engine, x, result, candidates, guides
                ):
                    continue
                return result
        # 该人数已有观测结果但没通过，就不再往更少的人数试
        if options:
            break
    return None


def _rendered_group(engine, mix, result, original, guides):
    """检查渲染后的这组音频在 context 模式下是否仍站得住脚，返回布尔值喵。"""
    signals = [c.audio for c in result]
    if not explains_mixture(mix, np.stack(signals), engine.sample_rate):
        return False
    # 修复成功时已经在新 WAV 上核过角色和活度了；
    # 没经过修复的话，之前的投票针对的是 VAD 裁剪前的原始估计
    return result is not original or (
        all(contextual_speech(engine, s) for s in signals)
        and confirms_activity(engine, mix, signals, result, guides)
    )


def checked_edges(
    engine, x, sources, candidates, observations, guides=None, *, contextual=False
):
    """尝试修复裁剪边缘并复验；失败或异常时退回原候选喵。"""
    # 边缘测量只是可选步骤，失败不能丢掉已经验证过的那组
    try:
        repaired = propose_edges(
            engine, x, sources, candidates, observations, contextual=contextual
        )
        if repaired and confirms_activity(
            engine, x, [c.audio for c in repaired], repaired, guides
        ):
            return repaired
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return candidates


def confirms_activity(
    engine, x, sources, candidates, guides=None, *, strict=False
) -> bool:
    """逐轨单独验证、再两两成对验证活度，并检查 context 偏移后的结果，返回布尔值喵。"""
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    count = len(candidates)
    if strict and (
        count not in (2, 3)
        or len(sources) != count
        or any(
            not isinstance(a, np.ndarray)
            or np.ma.isMaskedArray(a)
            or a.shape != x.shape
            or a.dtype.kind != "f"
            or not np.isfinite(a).all()
            for a in (x, *sources)
        )
        or any(
            not valid_embedding(c.embedding)
            or c.embedding.shape != candidates[0].embedding.shape
            for c in candidates
        )
    ):
        return False
    signals = [x, *sources]
    if count > 2:
        signals.extend(a + b for a, b in combinations(sources, 2))
    signals = [normalize_level(a) for a in signals]
    # 原点和偏移 0.8 秒各测一次，防止结果只在某个时间位置碰巧成立
    for offset in (0, round(0.8 * engine.sample_rate)):
        data = diarizer.local_activity(signals, offset)
        if data is None or (
            strict and not valid_pair_activity(data, len(signals), len(x), offset)
        ):
            return False
        labels, centers, hop = data
        if not _supports_sources(labels, hop, count):
            return False
        if offset:
            continue
        # 替换完整分轨时，每位说话人都必须有独立的双向身份依据。
        if holds_identity(
            engine, candidates, labels[1 : 1 + count], centers, hop, strict=strict
        ):
            continue
        if strict or not retained_voice_with_interjection(
            engine, x, guides, candidates, labels, centers, hop
        ):
            return False
    return True
