"""借用重复的盲分离观测，补回未通过整段相关性门槛的重叠说话人。"""

from __future__ import annotations

import numpy as np

from .context import _DecomposerContext
from .independent_speech import ORIGIN
from .shift_consensus import separation_views
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _simultaneous
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate


def retry_quiet_overlap(
    engine: _DecomposerContext,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """弱插话常低于整段残差重试线。只有同时出现独立波形和重叠标签才补跑分离。"""
    rate = engine.sample_rate
    diarizer = getattr(engine, "_diarizer", None)
    if (
        len(old) != 1
        or diarizer is None
        or len(mix) > 8 * rate
        or getattr(engine, "_gallery", None) is not None
        or not _simultaneous(old[0].audio, residual, rate)
    ):
        return None
    activity = diarizer.local_activity([mix], 0)
    if activity is None:
        return None
    labels, _, hop = activity
    if np.count_nonzero(labels[0].sum(axis=1) >= 2) * hop < 0.32:
        return None
    if not consistent_role(engine, mix, "speech"):
        return None
    return recover_complement(engine, mix, old, separation_views(engine, mix))


def _unassigned_image(
    remainder: np.ndarray, views: list[np.ndarray]
) -> tuple[np.ndarray, list[int]] | None:
    """每次分离都必须有唯一、同相的未分配波形。禁止直接将整条背景当作人声。"""
    if len(views) < 3:
        return None
    images: list[np.ndarray] = []
    matches: list[int] = []
    for view in views:
        scores = np.array([correlation(remainder, z) for z in view])
        k = int(np.argmax(scores))
        rival = np.max(np.abs(np.delete(scores, k)))
        if scores[k] < 0.75 or scores[k] - rival < 0.35:
            return None
        image = view[k]
        if any(correlation(image, other) < 0.90 for other in images):
            return None
        images.append(image)
        matches.append(k)
    return np.mean(images, axis=0), matches


def recover_complement(
    engine: _DecomposerContext,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    views: list[np.ndarray],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """保留旧轨的全部波形，仅把可复现且同时发言的独立声源从背景移出。"""
    if (
        not 1 <= len(old) < min(3, engine.config.max_speakers)
        or getattr(engine, "_gallery", None) is not None
        or any(c.speaker_id or c.identity_ambiguous for c in old)
    ):
        return None
    # 常规候选在门控、去重、排序后可能已变化，用实际会落盘的轨重新求差。
    residual = mix.copy()
    for guide in old:
        residual -= guide.audio
    matched = _unassigned_image(residual, views)
    if matched is None:
        return None
    image, indices = matched
    if np.linalg.norm(image) < 0.18 * np.linalg.norm(mix):
        return None
    rate = engine.sample_rate
    candidate = engine._analyze_candidate(image, ORIGIN)
    if candidate is None or candidate.duration < 1.2 or candidate.confidence < 0.75:
        return None
    # 窄带分离器不含 4 kHz 以上的清辅音。仅当多个视图投影到同一条轨，
    # 且确实解释了剩余能量的主要部分时，才按原发言边界回填。
    projections = [
        project_speech(mix, list(view), rate)[i]
        for i, view in zip(indices, views, strict=True)
    ]
    projected = np.mean(projections, axis=0)
    if (
        np.linalg.norm(projected - image) > 0.25 * np.linalg.norm(image)
        and np.linalg.norm(residual - projected)
        < 0.75 * np.linalg.norm(residual - image)
        and all(correlation(projected, z) >= 0.95 for z in projections)
    ):
        image = projected
    candidate = _restore_turn_edges(candidate, image, rate, engine.config.fade_ms)
    y = candidate.audio
    if not any(_simultaneous(y, c.audio, rate) for c in old):
        return None
    # 新轨不得是已知声纹、串音或延时反射。同一时间有能量不能单独作为第二人的证据。
    if any(
        candidate.embedding @ c.embedding >= engine._engine_config.match_threshold
        or abs(correlation(y, c.audio)) > 0.15
        or engine._lagged_waveform_correlation(y, c.audio, rate) >= 0.20
        for c in old
    ):
        return None
    remaining = residual - y
    if (
        np.linalg.norm(remaining) > 0.65 * np.linalg.norm(residual)
        or not consistent_role(engine, y, "speech")
    ):
        return None
    candidate.origins = (*candidate.origins, "sepformer:overlap_complement")
    return [*old, candidate], remaining
