"""Music-first 路线的人声活动检测与语义区域分类喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..soundscape import SoundscapeFrame
from .constants import (
    _MUSIC_FIRST_ACTIVITY_GAP_SECONDS,
    _MUSIC_FIRST_ISOLATED_GUARD_SECONDS,
    _MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS,
    _MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD,
    _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
    _MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS,
    _MUSIC_FIRST_RAW_ACTIVITY_SECONDS,
    _MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS,
    _MUSIC_FIRST_VOCAL_HOP_SECONDS,
    _MUSIC_FIRST_VOCAL_MIN_DBFS,
    _MUSIC_FIRST_VOCAL_RELATIVE_DB,
    _MUSIC_FIRST_VOCAL_WINDOW_SECONDS,
)
from .types import _ClassifiedVocalRegion

_MUSIC_STEM_CHUNK_SAMPLES = 262_144
_MUSIC_VOCAL_STAT_BATCH = 256


def _centered_chunk(
    samples: np.ndarray, start: int, end: int, mean: float
) -> np.ndarray:
    """按 remove_dc 的 float32 舍入口径返回分块中心化结果喵。"""
    return (np.asarray(samples[start:end], dtype=np.float64) - mean).astype(
        np.float32
    ).astype(np.float64)


def _fit_music_stems(
    mixture: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """把 Spleeter 的两条 stem 线性拟合回原 mixture，但不改它们各自的 mask 喵。"""
    if len(mixture) == 0 or not (len(mixture) == len(vocals) == len(accompaniment)):
        return None
    vocal_flat = np.asarray(vocals, dtype=np.float32).reshape(-1)
    accompaniment_flat = np.asarray(accompaniment, dtype=np.float32).reshape(-1)
    mixture_flat = np.asarray(mixture, dtype=np.float32).reshape(-1)
    vocal_mean = float(np.mean(vocal_flat, dtype=np.float64))
    accompaniment_mean = float(np.mean(accompaniment_flat, dtype=np.float64))
    mixture_mean = float(np.mean(mixture_flat, dtype=np.float64))
    # 只累计两列最小二乘需要的 2x2 Gram 矩阵和右端项，避免构造 (N, 2) float64 矩阵喵。
    vocal_sq = accompaniment_sq = vocal_accompaniment = 0.0
    vocal_target = accompaniment_target = 0.0
    for start in range(0, len(vocal_flat), _MUSIC_STEM_CHUNK_SAMPLES):
        end = min(len(vocal_flat), start + _MUSIC_STEM_CHUNK_SAMPLES)
        vocal = _centered_chunk(vocal_flat, start, end, vocal_mean)
        accompaniment = _centered_chunk(
            accompaniment_flat, start, end, accompaniment_mean
        )
        target = _centered_chunk(mixture_flat, start, end, mixture_mean)
        vocal_sq += float(np.dot(vocal, vocal))
        accompaniment_sq += float(np.dot(accompaniment, accompaniment))
        vocal_accompaniment += float(np.dot(vocal, accompaniment))
        vocal_target += float(np.dot(vocal, target))
        accompaniment_target += float(np.dot(accompaniment, target))
    gram = np.asarray(
        (
            (vocal_sq, vocal_accompaniment),
            (vocal_accompaniment, accompaniment_sq),
        ),
        dtype=np.float64,
    )
    rhs = np.asarray((vocal_target, accompaniment_target), dtype=np.float64)
    coefficients, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
    if coefficients.shape != (2,) or not np.all(np.isfinite(coefficients)):
        return None
    # 系数太小等于没在重建，太大则说明拟合在乱放大，都直接判失败喵。
    if np.any((np.abs(coefficients) < 0.10) | (np.abs(coefficients) > 10.0)):
        return None
    vocal_coefficient = float(coefficients[0])
    accompaniment_coefficient = float(coefficients[1])
    fitted_vocals = np.empty(len(vocal_flat), dtype=np.float32)
    fitted_accompaniment = np.empty(len(vocal_flat), dtype=np.float32)
    target_sq = residual_sq = 0.0
    for start in range(0, len(vocal_flat), _MUSIC_STEM_CHUNK_SAMPLES):
        end = min(len(vocal_flat), start + _MUSIC_STEM_CHUNK_SAMPLES)
        fitted_vocal_chunk = (
            vocal_flat[start:end] * vocal_coefficient
        ).astype(np.float32)
        fitted_accompaniment_chunk = (
            accompaniment_flat[start:end] * accompaniment_coefficient
        ).astype(np.float32)
        fitted_vocals[start:end] = fitted_vocal_chunk
        fitted_accompaniment[start:end] = fitted_accompaniment_chunk
        target = _centered_chunk(mixture_flat, start, end, mixture_mean)
        reconstructed = fitted_vocal_chunk.astype(np.float64) + (
            fitted_accompaniment_chunk
        )
        target_sq += float(np.dot(target, target))
        residual = target - reconstructed
        residual_sq += float(np.dot(residual, residual))
    # 相对重建误差，用 target 的范数归一化，分母留 1e-12 防除零。
    error = float(np.sqrt(residual_sq) / max(1e-12, float(np.sqrt(target_sq))))
    if not np.isfinite(error):
        return None
    return fitted_vocals, fitted_accompaniment, error


def _detect_vocal_activity(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    relative_threshold_db: float = _MUSIC_FIRST_VOCAL_RELATIVE_DB,
    merge_gap_seconds: float = _MUSIC_FIRST_ACTIVITY_GAP_SECONDS,
    min_raw_duration_seconds: float = _MUSIC_FIRST_RAW_ACTIVITY_SECONDS,
    min_duration_seconds: float = _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
) -> list[tuple[float, float]]:
    """在语义分类之前先粗检人声段，返回合并并过滤后的时间区间列表喵。"""
    if len(vocals) == 0 or len(vocals) != len(accompaniment):
        return []
    # 窗口和 hop 都至少一个采样点，录音太短时下面会直接返回空列表。
    window = max(1, round(_MUSIC_FIRST_VOCAL_WINDOW_SECONDS * sample_rate))
    hop = max(1, round(_MUSIC_FIRST_VOCAL_HOP_SECONDS * sample_rate))
    if len(vocals) < window:
        return []
    starts = np.arange(0, len(vocals) - window + 1, hop, dtype=np.int64)
    vocal_windows = np.lib.stride_tricks.sliding_window_view(vocals, window)
    accompaniment_windows = np.lib.stride_tricks.sliding_window_view(
        accompaniment, window
    )
    vocal_rms = np.empty(len(starts), dtype=np.float64)
    accompaniment_rms = np.empty(len(starts), dtype=np.float64)
    for batch_start in range(0, len(starts), _MUSIC_VOCAL_STAT_BATCH):
        batch_end = min(len(starts), batch_start + _MUSIC_VOCAL_STAT_BATCH)
        batch_starts = starts[batch_start:batch_end]
        vocal_batch = vocal_windows[batch_starts]
        accompaniment_batch = accompaniment_windows[batch_starts]
        vocal_rms[batch_start:batch_end] = np.sqrt(
            np.maximum(
                0.0,
                np.mean(
                    np.square(vocal_batch, dtype=np.float64),
                    axis=1,
                ),
            )
        )
        accompaniment_rms[batch_start:batch_end] = np.sqrt(
            np.maximum(
                0.0,
                np.mean(
                    np.square(accompaniment_batch, dtype=np.float64),
                    axis=1,
                ),
            )
        )
    active: list[tuple[int, int]] = []
    run_start: int | None = None
    for frame_index, offset in enumerate(starts.tolist()):
        vocal_level = float(vocal_rms[frame_index])
        accompaniment_level = float(accompaniment_rms[frame_index])
        # 绝对电平低于 -120 dBFS 当作静音，避免对 0 取对数。
        vocal_db = (
            20.0 * np.log10(vocal_level) if vocal_level > 1e-12 else -120.0
        )
        accompaniment_db = (
            20.0 * np.log10(accompaniment_level)
            if accompaniment_level > 1e-12
            else -120.0
        )
        # 两个条件都要满足：绝对电平够响，而且明显比伴奏高出一截，才算是人声活动喵。
        is_active = bool(
            vocal_db >= _MUSIC_FIRST_VOCAL_MIN_DBFS
            and vocal_db - accompaniment_db >= relative_threshold_db
        )
        if is_active and run_start is None:
            run_start = offset
        elif not is_active and run_start is not None:
            active.append((run_start, offset + window))
            run_start = None
    if run_start is not None:
        active.append((run_start, len(vocals)))

    # 先扔掉太短的原始段，再把间隔不超过 max_gap 的相邻段拼起来，最后按最小时长过滤喵。
    merged: list[list[int]] = []
    max_gap = round(merge_gap_seconds * sample_rate)
    min_raw_duration = round(min_raw_duration_seconds * sample_rate)
    min_duration = round(min_duration_seconds * sample_rate)
    for start, end in active:
        if end - start < min_raw_duration:
            continue
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [
        (start / sample_rate, end / sample_rate)
        for start, end in merged
        if end - start >= min_duration
    ]


def _add_isolated_quiet_speech_activity(
    activity: Sequence[tuple[float, float]],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    frames: Sequence[SoundscapeFrame],
    sample_rate: int,
) -> list[tuple[float, float]]:
    """捞回又短又轻的孤立语音小岛，但绝不把已有的 turn 桥接起来喵。

    主活动检测在响亮的音乐旁边故意偏向精确率，于是一个简短的回答即使满足同样
    的相对电平门槛，也会因为时长不够被丢掉。这里只恢复语义 speech 证据足够强的
    孤立小岛，这样轻呼吸、音乐残留以及两个已有 turn 之间的空隙都没法把说话人
    粘在一起。
    """
    primary = list(activity)
    # 放宽时长门槛再检一遍，但合并间隔设成 0，保证每段都是独立的原始活动喵。
    relaxed = _detect_vocal_activity(
        vocals,
        accompaniment,
        sample_rate,
        merge_gap_seconds=0.0,
        min_raw_duration_seconds=_MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS,
        min_duration_seconds=_MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS,
    )
    additions: list[tuple[float, float]] = []
    for start, end in relaxed:
        # 离任何已有区间不到 guard 时间就放弃，不然会把相邻 turn 连起来，杂鱼。
        if any(
            start < existing_end + _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            and end > existing_start - _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            for existing_start, existing_end in primary
        ):
            continue
        speech_probability, _music_probability, _singing_probability = (
            _weighted_frame_scores(frames, start, end)
        )
        if speech_probability < _MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD:
            continue
        additions.append((start, end))
    return sorted([*primary, *additions])


def _weighted_frame_scores(
    frames: Sequence[SoundscapeFrame], start: float, end: float
) -> tuple[float, float, float]:
    """按与区间重叠的时长加权，返回 speech、music、singing 三个概率喵。"""
    speech = music = singing = total = 0.0
    for frame in frames:
        overlap = min(end, frame.end) - max(start, frame.start)
        if overlap <= 0.0:
            continue
        scores = dict(frame.scores)
        speech += frame.speech_probability * overlap
        music += scores.get("music", 0.0) * overlap
        singing += scores.get("singing", 0.0) * overlap
        total += overlap
    # 完全没和任何帧重叠时返回全零，别除出 NaN 来。
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    return speech / total, music / total, singing / total


def _classify_vocal_regions(
    intervals: Sequence[tuple[float, float]],
    frames: Sequence[SoundscapeFrame],
    *,
    speech_threshold: float,
    event_threshold: float,
) -> list[_ClassifiedVocalRegion]:
    """把每个活动区间按加权语义概率标成 speech、vocal_music 或 other 喵。"""
    classified: list[_ClassifiedVocalRegion] = []
    for start, end in intervals:
        speech, music, singing = _weighted_frame_scores(frames, start, end)
        # 判定顺序有讲究：先认 speech，再认 vocal_music，剩下的才归到 other。
        if speech >= speech_threshold:
            kind = "speech"
            confidence = speech
        elif singing >= event_threshold or music >= event_threshold:
            kind = "vocal_music"
            confidence = max(music, singing)
        else:
            # other 的置信度取「离任意一类有多远」，三个概率都很低时反而更确定喵。
            kind = "other"
            confidence = max(0.0, 1.0 - max(speech, music, singing))
        classified.append(
            _ClassifiedVocalRegion(
                start=start,
                end=end,
                kind=kind,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                speech_probability=speech,
                music_probability=music,
                singing_probability=singing,
            )
        )
    return classified


def _merge_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
) -> list[_ClassifiedVocalRegion]:
    """合并同类且间隔够近的相邻区间，概率按各自时长加权平均喵。"""
    merged: list[_ClassifiedVocalRegion] = []
    for region in sorted(regions, key=lambda item: item.start):
        # 每类有自己的合并间隔上限：speech、vocal_music、other 各用各自常量。
        if (
            merged
            and merged[-1].kind == region.kind
            and region.start - merged[-1].end
            <= (
                _MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS
                if region.kind == "speech"
                else _MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS
                if region.kind == "vocal_music"
                else _MUSIC_FIRST_ACTIVITY_GAP_SECONDS
            )
        ):
            previous = merged[-1]
            # duration 之和留 1e-9 下限，防止两段都是零时长时除零。
            total = max(1e-9, previous.duration + region.duration)
            merged[-1] = _ClassifiedVocalRegion(
                start=previous.start,
                end=max(previous.end, region.end),
                kind=region.kind,
                confidence=(
                    previous.confidence * previous.duration
                    + region.confidence * region.duration
                )
                / total,
                speech_probability=(
                    previous.speech_probability * previous.duration
                    + region.speech_probability * region.duration
                )
                / total,
                music_probability=(
                    previous.music_probability * previous.duration
                    + region.music_probability * region.duration
                )
                / total,
                singing_probability=(
                    previous.singing_probability * previous.duration
                    + region.singing_probability * region.duration
                )
                / total,
            )
        else:
            merged.append(region)
    return merged


def _pad_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
    *,
    padding: float,
    duration: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """给每个区间做 padding，同时不允许类别不同的区间互相重叠喵。"""
    ordered = sorted(regions, key=lambda item: item.start)
    # 先把每段向两边各扩 padding 秒，并夹在 [0, duration] 范围内。
    bounds = [
        [max(0.0, item.start - padding), min(duration, item.end + padding)]
        for item in ordered
    ]
    # 扩完后撞上了、并且原区间本来不重叠，就在原边界的中点切开，谁也不许多占喵。
    for index in range(len(ordered) - 1):
        left, right = ordered[index], ordered[index + 1]
        if bounds[index][1] <= bounds[index + 1][0]:
            continue
        if left.end <= right.start:
            split = (left.end + right.start) / 2.0
            bounds[index][1] = min(bounds[index][1], split)
            bounds[index + 1][0] = max(bounds[index + 1][0], split)
    return [
        (region, start, end)
        for region, (start, end) in zip(ordered, bounds, strict=True)
        # 撞完之后被压成零长甚至负长的区间直接丢掉。
        if end > start
    ]
