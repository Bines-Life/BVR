"""用独立的帧级重叠判定，来核对稳定分离出来的波形靠不靠谱喵。"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from ..separation.pair_activity import valid_pair_activity
from .activity_edges import propose_edges
from .activity_identity import (
    _positions,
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


def _pairs(labels: np.ndarray, count: int):
    """逐对给出两人都发声的帧和混音也支持二者并发的帧。"""
    original = labels[0].sum(axis=1) >= 2
    single = labels[1 : count + 1].sum(axis=2) == 1
    for k, (i, j) in enumerate(combinations(range(count), 2)):
        # 三人时 pyannote 每帧最多激活两槽，同时要求该对混音的独立观测。
        pair = original if count == 2 else labels[1 + count + k].sum(axis=1) >= 2
        together = single[i] & single[j]
        yield together, pair & together & original


def _supports_sources(labels: np.ndarray, hop: float, count: int) -> bool:
    """检查帧级标签是否支持当前候选数，返回是否成立的布尔值喵。"""
    # 槽位编号只在各自输入内有效，跨输入要比时间而不是比槽位下标。
    # 同一输出里若出现第二个反复出现的槽位就直接否决，哪怕两把声音在这轨上
    # 交替出现、从不重叠也一样。
    if labels.shape[2] < 2:
        return False
    for row in labels[1 : count + 1]:
        duration = np.sort(row.sum(axis=0) * hop)
        # 主槽位要够长，次槽位占比要够小，否则说明这一路混进了两个人
        if duration[-1] < 0.6 or duration[-2] > max(0.10, 0.04 * duration[-1]):
            return False
    for together, evidence in _pairs(labels, count):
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


def _valid_replacement(engine, x, sources, candidates):
    """声纹和活动必须来自同一份完整候选波形，不能分别验证后拼接。"""
    if (
        engine.sample_rate != 16000
        or not isinstance(x, np.ndarray)
        or x.ndim != 1
        or not 0 < x.size <= round(9.2 * engine.sample_rate)
        or len(candidates) not in (2, 3)
        or len(sources) != len(candidates)
        or np.ma.isMaskedArray(sources)
    ):
        return False
    if any(
        not isinstance(a, np.ndarray)
        or np.ma.isMaskedArray(a)
        or a.shape != x.shape
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
        for a in (x, *sources)
    ):
        return False
    dim = getattr(getattr(engine, "_embedder", None), "dim", None)
    return all(
        isinstance(c.audio, np.ndarray)
        and not np.ma.isMaskedArray(c.audio)
        and c.audio.dtype.kind == "f"
        and np.array_equal(c.audio, source)
        and isinstance(c.confidence, (int, float, np.floating))
        and not isinstance(c.confidence, bool)
        and 0 <= c.confidence <= 1
        and valid_embedding(c.embedding)
        and c.embedding.shape == candidates[0].embedding.shape
        and (dim is None or c.embedding.size == dim)
        for c, source in zip(candidates, sources, strict=True)
    )


def confirms_activity(
    engine, x, sources, candidates, guides=None, *, strict=False
) -> bool:
    """严格复核要求两次测量在原采样轴上支持同一对人同时发声。"""
    diarizer = engine._diarizer
    if diarizer is None or (
        strict and not _valid_replacement(engine, x, sources, candidates)
    ):
        return False
    count = len(candidates)
    signals = [x, *sources]
    if count > 2:
        signals.extend(a + b for a, b in combinations(sources, 2))
    signals = [normalize_level(a) for a in signals]
    if strict:
        if any(not np.isfinite(a).all() or not np.any(a) for a in signals):
            return False
        shape = (count * (count - 1) // 2, len(x))
        possible = np.zeros(shape, dtype=bool)
        confirmed = np.ones(shape, dtype=bool)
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
        if strict:
            # 两次推理的槽号不能对齐，只比较原采样时钟上的活动区间。
            # 双人混音若在全程激活了第三个槽，无法排除轮流讲话的第三人。
            if count == 2 and labels[0].any(axis=0).sum() > count:
                return False
            centers = centers.astype(np.intp, copy=False)
            width = round(hop * engine.sample_rate)
            for k, (both, evidence) in enumerate(_pairs(labels, count)):
                possible[k, _positions(len(x), centers[both], width)] = True
                observed = np.zeros(len(x), dtype=bool)
                observed[_positions(len(x), centers[evidence], width)] = True
                confirmed[k] &= observed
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
    if strict:
        shared = confirmed.sum(axis=1)
        return bool(
            np.all(shared >= 0.32 * engine.sample_rate)
            and np.all(shared >= 0.70 * possible.sum(axis=1))
        )
    return True
