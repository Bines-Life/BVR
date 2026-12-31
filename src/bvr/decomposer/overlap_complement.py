"""借用重复的盲分离观测，补回未通过整段相关性门槛的重叠说话人。"""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate

from ..audio import normalize_level
from ..models.sync import wideband_checkpoint
from .context import _DecomposerContext
from .independent_speech import ORIGIN
from .shift_consensus import separation_views, tile_evidence
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _simultaneous
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

# 用宽带模型独立复核没有占据大部分残差的第二人。
WEAK_ORIGIN = "convtasnet:verified_overlap"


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


def _corroborated_image(
    views: list[np.ndarray], primary: np.ndarray, residual: np.ndarray
) -> np.ndarray | None:
    """在三个错位视图中查找唯一的独立语音波形，不能用全段残差做新轨。"""
    if len(views) < 3:
        return None
    level = np.linalg.norm(primary)
    images = []
    for first in views[0]:
        # 主轨的同时拷贝、能量过低或几乎不解释剩余信号的流无需再校验。
        if (
            not 0.12 * level <= np.linalg.norm(first) <= 0.60 * level
            or abs(correlation(first, primary)) > 0.15
            or correlation(first, residual) < 0.40
        ):
            continue
        group = [first]
        for view in views[1:]:
            best = max(view, key=lambda z: correlation(first, z))
            if any(correlation(best, z) < 0.90 for z in group):
                break
            group.append(best)
        if len(group) == len(views):
            images.append(np.mean(group, axis=0))
    return images[0] if len(images) == 1 else None


def _moving_copy(primary: np.ndarray, weak: np.ndarray, rate: int) -> bool:
    """逐窗在整条主轨上找相关峰，排除延时变化使整段相关性变低的回声。"""
    # 最多 8 秒。用累积能量归一化每个候选位置，避免大声片段主导所有匹配。
    width = round(0.16 * rate)
    x = primary.astype(float)
    energy = np.r_[0.0, np.cumsum(x * x)]
    total = float(weak @ weak)
    explained = 0.0
    for start in range(0, len(weak), width):
        part = weak[start : start + width].astype(float)
        power = float(part @ part)
        if len(part) < width // 2 or power < 0.001 * total:
            continue
        dots = correlate(x, part, mode="valid", method="fft")
        reference = energy[len(part) :] - energy[: -len(part)]
        projection = float(np.max(dots**2 / np.maximum(1e-12, reference)))
        if projection > 0.65**2 * power:
            explained += projection
            if explained >= 0.25 * total:
                return True
    return False


def _aligned_overlap(
    engine: _DecomposerContext, mix: np.ndarray, first: np.ndarray, second: np.ndarray
) -> bool:
    """只有原混音和两条人声相加后都能在相同时段检出重叠，才能补轨。"""
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    rate = engine.sample_rate
    pair = np.stack([first, second])
    clips = [normalize_level(x) for x in (mix, first + second)]
    common = np.ones(len(mix), dtype=bool)
    for offset in (0, round(0.8 * rate)):
        activity = diarizer.local_activity(clips, offset)
        if activity is None:
            return False
        labels, centers, hop = activity
        if (
            labels.ndim != 3
            or labels.shape[:2] != (2, len(centers))
            or not len(centers)
            or not 0 < hop <= 0.1
        ):
            return False
        # 限定在两条导出语音都有能量的时刻，排除标签拖尾或不相关的片段。
        pos = np.clip(
            centers[:, None] + np.arange(-rate // 40, rate // 40, 4), 0, len(mix) - 1
        )
        power = np.mean(pair[:, pos] ** 2, axis=-1)
        both = (power > 0.01 * power.max(axis=1, keepdims=True)).all(axis=0)
        evidence = both & (labels.sum(axis=-1) >= 2).all(axis=0)
        if evidence.sum() * hop < 0.32 or evidence.sum() < 0.5 * both.sum():
            return False
        # 偏移会改变帧中心，先按每帧实际覆盖的采样区间对齐，再取交集。
        mask = np.zeros(len(mix), dtype=bool)
        step = round(hop * rate)
        for center in centers[evidence]:
            start = int(center) - step // 2
            mask[max(0, start) : min(len(mix), start + step)] = True
        common &= mask
    return bool(common.sum() >= 0.32 * rate)


def _recover_weak_voice(
    engine: _DecomposerContext,
    mix: np.ndarray,
    guide: _SpeechCandidate,
    residual: np.ndarray,
    views: list[np.ndarray],
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """短单声道对白中，独立复核与回声、底噪共存的较弱人声。"""
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    diarizer = getattr(engine, "_diarizer", None)
    if (
        witness is None
        or not witness.available
        or diarizer is None
        or not 2 * rate <= len(mix) <= 8 * rate
        or not 0.80 <= guide.confidence <= 1.0
        or guide.duration < 1.2
        or engine.config.num_speakers != -1
        or engine.config.gallery_guided
        or bool(getattr(engine, "_gallery_warning", ""))
        or engine._pending_speech_bus is not None
    ):
        return None
    primary = guide.audio
    image = _corroborated_image(views, primary, residual)
    if image is None or not _simultaneous(primary, image, rate):
        return None
    # 这条可选恢复路径只使用本地校验通过的权重，缺失或损坏时保留原轨。
    if wideband_checkpoint(witness.root, download=False, asset=witness.asset) is None:
        return None
    wide = witness.separate(mix)
    if wide is None:
        return None
    other = max(wide, key=lambda z: correlation(image, z))
    # 短促的高能量交叠不足以证明整段同源。再按与分离一致性检查相同的
    # 320 ms 窗统计争议片段，要求至少三个有声窗一致且分歧能量占比低。
    active, bad, power = tile_evidence(image[None, :], other[None, :], rate)
    estimate = (image + other) * 0.5
    if (
        correlation(image, other) < 0.85
        or not 0.65 <= np.linalg.norm(other) / np.linalg.norm(image) <= 1.5
        or np.count_nonzero(active & ~bad) < 3
        or power[bad].sum() > 0.10 * power.sum()
        or not consistent_role(engine, image, "speech")
        or not consistent_role(engine, estimate, "speech")
    ):
        return None
    candidate = engine._analyze_candidate(estimate, ORIGIN)
    if (
        candidate is None
        or candidate.duration < 1.2
        or not 0.80 <= candidate.confidence <= 1.0
    ):
        return None
    candidate = _restore_turn_edges(candidate, estimate, rate, engine.config.fade_ms)
    y = candidate.audio
    remaining = residual - y
    if any(
        not np.isfinite(v).all() or np.linalg.norm(v) < 1e-5
        for v in (candidate.embedding, guide.embedding)
    ):
        return None
    if (
        correlation(candidate.embedding, guide.embedding)
        >= engine._engine_config.match_threshold
        or not _simultaneous(y, primary, rate)
        or abs(correlation(y, primary)) > 0.15
        or engine._lagged_waveform_correlation(
            y, primary, rate, min_lag_seconds=0.0, max_lag_seconds=len(y) / rate
        )
        >= 0.18
        or np.linalg.norm(remaining) > 0.90 * np.linalg.norm(residual)
        or abs(correlation(remaining, y)) > 0.15
        or _moving_copy(primary, y, rate)
        or not _aligned_overlap(engine, mix, primary, y)
    ):
        return None
    candidate.origins = (*candidate.origins, WEAK_ORIGIN)
    return [guide, candidate], remaining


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
        if len(old) == 1:
            return _recover_weak_voice(engine, mix, old[0], residual, views)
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
    if np.linalg.norm(remaining) > 0.65 * np.linalg.norm(
        residual
    ) or not consistent_role(engine, y, "speech"):
        return None
    candidate.origins = (*candidate.origins, "sepformer:overlap_complement")
    return [*old, candidate], remaining
