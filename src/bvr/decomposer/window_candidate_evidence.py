"""裁剪窗口化说话人 track 时用到的纯证据计算工具喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import remove_dc
from ..embedding import weighted_aggregate
from ..timeline import merge_intervals
from .audio_ops import _window_variances
from .constants import (
    _WINDOWED_GATING_ANCHOR_FRAME_MS,
    _WINDOWED_GATING_ANCHOR_HOP_MS,
    _WINDOWED_GATING_ANCHOR_MERGE_GAP_SECONDS,
    _WINDOWED_GATING_ANCHOR_MIN_SECONDS,
    _WINDOWED_GATING_DOMINANCE_DB,
    _WINDOWED_MERGE_BLOCK_SECONDS,
    _WINDOWED_MERGE_MAX_GAIN,
    _WINDOWED_MERGE_MIN_IMPROVEMENT_RATIO,
)
from .types import _SpeechCandidate

_EVIDENCE_CHUNK_SAMPLES = 262_144


def _activity_mask(audio: np.ndarray) -> np.ndarray:
    """按绝对值阈值 ``1e-7`` 生成活动掩码，返回展平后的 bool 数组。"""
    array = np.asarray(audio, dtype=np.float32).reshape(-1)
    return np.abs(array) > 1e-7


def _exclusive_energy_ratios(
    candidates: Sequence[_SpeechCandidate],
) -> list[float]:
    """返回每个候选在“别人都不活跃的区域”里占自身能量的比例。

    空输入返回空列表；总能量可忽略的候选占比记为 0.0 喵。
    """
    if not candidates:
        return []
    length = max(len(candidate.audio) for candidate in candidates)
    # 先累计每个采样点被多少候选占用，后面只保留一份计数数组喵。
    active_counts = np.zeros(length, dtype=np.uint16)
    for candidate in candidates:
        source = np.asarray(candidate.audio, dtype=np.float32).reshape(-1)
        for start in range(0, len(source), _EVIDENCE_CHUNK_SAMPLES):
            end = start + _EVIDENCE_CHUNK_SAMPLES
            chunk = source[start:end]
            active_counts[start : start + len(chunk)] += _activity_mask(chunk)
    ratios: list[float] = []
    for candidate in candidates:
        source = np.asarray(candidate.audio, dtype=np.float32).reshape(-1)
        total_energy = 0.0
        exclusive_energy = 0.0
        for start in range(0, len(source), _EVIDENCE_CHUNK_SAMPLES):
            end = start + _EVIDENCE_CHUNK_SAMPLES
            mask = _activity_mask(source[start:end])
            if not np.any(mask):
                continue
            chunk = np.asarray(source[start:end], dtype=np.float64)
            active = chunk[mask]
            total_energy += float(np.dot(active, active))
            exclusive_mask = mask & (
                active_counts[start : start + len(chunk)] == 1
            )
            if np.any(exclusive_mask):
                exclusive = chunk[exclusive_mask]
                exclusive_energy += float(np.dot(exclusive, exclusive))
        total = total_energy
        if total <= 1e-12:
            ratios.append(0.0)
            continue
        ratios.append(float(exclusive_energy / total))
    return ratios


def _active_waveform_correlation(
    first: _SpeechCandidate,
    second: _SpeechCandidate,
) -> float:
    """只在两条 track 同时活跃的位置上测对齐后的波形相似度，返回 0～1。

    重叠活跃点不足 800 个或任一方能量几乎为零时返回 0.0 喵。
    """
    length = min(len(first.audio), len(second.audio))
    if length == 0:
        return 0.0
    left_source = np.asarray(first.audio, dtype=np.float32).reshape(-1)
    right_source = np.asarray(second.audio, dtype=np.float32).reshape(-1)
    active_count = 0
    sum_left = sum_right = 0.0
    sum_left_sq = sum_right_sq = sum_left_right = 0.0
    for start in range(0, length, _EVIDENCE_CHUNK_SAMPLES):
        end = min(length, start + _EVIDENCE_CHUNK_SAMPLES)
        active = _activity_mask(left_source[start:end]) & _activity_mask(
            right_source[start:end]
        )
        count = int(np.count_nonzero(active))
        if count == 0:
            continue
        left = np.asarray(left_source[start:end][active], dtype=np.float64)
        right = np.asarray(right_source[start:end][active], dtype=np.float64)
        active_count += count
        sum_left += float(np.sum(left))
        sum_right += float(np.sum(right))
        sum_left_sq += float(np.dot(left, left))
        sum_right_sq += float(np.dot(right, right))
        sum_left_right += float(np.dot(left, right))
    # 共同活跃的采样点太少，相关性没有统计意义，当作不相关
    if active_count < 800:
        return 0.0
    left_norm_sq = sum_left_sq - sum_left * sum_left / active_count
    right_norm_sq = sum_right_sq - sum_right * sum_right / active_count
    denominator = float(np.sqrt(max(0.0, left_norm_sq * right_norm_sq)))
    if denominator <= 1e-12:
        return 0.0
    centered_dot = sum_left_right - sum_left * sum_right / active_count
    return abs(float(centered_dot) / denominator)


def _clip_overlap_seconds(
    first: _SpeechCandidate,
    second: _SpeechCandidate,
) -> float:
    """交集时长：对两条候选的 ``clips`` 两两求重叠并累加，单位秒。"""
    overlap = 0.0
    for first_start, first_end, _ in first.clips:
        for second_start, second_end, _ in second.clips:
            start = max(first_start, second_start)
            end = min(first_end, second_end)
            if end > start:
                overlap += end - start
    return overlap


def _residual_gain(
    candidate: _SpeechCandidate,
    kept: Sequence[_SpeechCandidate],
    mixture: np.ndarray | None,
) -> float | None:
    """估算这条候选的能量能在多大程度上减少“解释不掉的混音”，返回增益。

    ``mixture`` 为 ``None``、候选没有活跃段或能量过低时返回 ``None`` 喵。
    """
    if mixture is None:
        return None
    candidate_source = np.asarray(candidate.audio, dtype=np.float32).reshape(-1)
    mixture_source = np.asarray(mixture, dtype=np.float32).reshape(-1)
    kept_sources = [
        np.asarray(item.audio, dtype=np.float32).reshape(-1) for item in kept
    ]
    active_count = 0
    candidate_sum_sq = 0.0
    before_sum_sq = 0.0
    after_sum_sq = 0.0
    for start in range(0, len(candidate_source), _EVIDENCE_CHUNK_SAMPLES):
        end = start + _EVIDENCE_CHUNK_SAMPLES
        mask = _activity_mask(candidate_source[start:end])
        count = int(np.count_nonzero(mask))
        if count == 0:
            continue
        projected = np.asarray(
            candidate_source[start:end][mask], dtype=np.float64
        )
        reference = np.zeros(len(projected), dtype=np.float64)
        if start < len(mixture_source):
            mixture_end = min(end, len(mixture_source))
            mixture_chunk = mixture_source[start:mixture_end][mask[: mixture_end - start]]
            reference[: len(mixture_chunk)] = mixture_chunk
        for kept_source in kept_sources:
            if start >= len(kept_source):
                continue
            kept_end = min(end, len(kept_source))
            kept_chunk = kept_source[start:kept_end][
                mask[: kept_end - start]
            ]
            reference[: len(kept_chunk)] -= kept_chunk
        active_count += count
        candidate_sum_sq += float(np.dot(projected, projected))
        before_sum_sq += float(np.dot(reference, reference))
        residual = reference - projected
        after_sum_sq += float(np.dot(residual, residual))
    if active_count == 0:
        return None
    candidate_energy = candidate_sum_sq / active_count
    if candidate_energy <= 1e-12:
        return None
    # 增益 = (减之前的残差能量 - 减之后的残差能量) / 候选自身能量
    before = before_sum_sq / active_count
    after = after_sum_sq / active_count
    return float((before - after) / candidate_energy)


def _projected_block_residual(
    residual: np.ndarray,
    audio: np.ndarray,
    *,
    maximum_gain: float,
) -> tuple[np.ndarray, float]:
    """把一个 block 投影到解释不掉的混音上，返回缩放后的 block 和能量减少量。

    增益被截断在 ``[0, maximum_gain]``，能量太低时返回全零和 0.0 喵。
    """
    length = len(residual)
    projected = np.zeros(length, dtype=np.float64)
    source = np.asarray(audio, dtype=np.float64).reshape(-1)[:length]
    projected[: len(source)] = source
    energy = float(np.dot(projected, projected))
    if energy <= 1e-12:
        return projected.astype(np.float32), 0.0
    # 最小二乘增益，裁到 [0, maximum_gain] 内保证非负且不过冲
    gain = float(np.clip(np.dot(residual, projected) / energy, 0.0, maximum_gain))
    scaled = projected * gain
    # ||r||² - ||r - g·p||² 展开后就是 2g·r·p - g²·p·p
    reduction = float(2.0 * gain * np.dot(residual, projected) - gain * gain * energy)
    return scaled.astype(np.float32), max(0.0, reduction)


def _merge_complementary_same_speaker(
    existing: _SpeechCandidate,
    candidate: _SpeechCandidate,
    others: Sequence[_SpeechCandidate],
    mixture: np.ndarray | None,
    sample_rate: int,
) -> tuple[_SpeechCandidate, float]:
    """把同说话人的窗口视角候选逐个 block 合并进 ``existing``。

    第二个返回值是候选比原 track 明显更能解释混音残差的总秒数，调用方靠它区分
    互补视图、完全重复和微弱的混合残差喵。
    """
    if mixture is None:
        return existing, 0.0
    # 合并粒度按常量秒数换算成采样点，至少 1 点
    block = max(1, round(_WINDOWED_MERGE_BLOCK_SECONDS * sample_rate))
    length = max(
        len(mixture),
        len(existing.audio),
        len(candidate.audio),
        *(len(item.audio) for item in others),
    )
    merged_audio = np.zeros(length, dtype=np.float32)
    advantage_samples = 0
    mixture_array = np.asarray(mixture, dtype=np.float32).reshape(-1)
    other_arrays = [
        np.asarray(item.audio, dtype=np.float32).reshape(-1) for item in others
    ]
    for start in range(0, length, block):
        end = min(length, start + block)
        # 每个 block 现算残差，省掉与整段录音等长的 float64 中间数组喵。
        reference = np.zeros(end - start, dtype=np.float64)
        if start < len(mixture_array):
            mixture_end = min(end, len(mixture_array))
            reference[: mixture_end - start] = mixture_array[start:mixture_end]
        for other in other_arrays:
            if start < len(other):
                other_end = min(end, len(other))
                reference[: other_end - start] -= other[start:other_end]
        reference_energy = float(np.dot(reference, reference))
        existing_block, existing_reduction = _projected_block_residual(
            reference,
            existing.audio[start:end],
            maximum_gain=_WINDOWED_MERGE_MAX_GAIN,
        )
        candidate_block, candidate_reduction = _projected_block_residual(
            reference,
            candidate.audio[start:end],
            maximum_gain=_WINDOWED_MERGE_MAX_GAIN,
        )
        if candidate_reduction > existing_reduction:
            merged_audio[start:end] = candidate_block
        else:
            merged_audio[start:end] = existing_block
        # 候选明显更优的 block 计入优势时长，阈值是 reference 能量乘以最小提升比例
        if (
            reference_energy > 1e-12
            and candidate_reduction - existing_reduction
            >= _WINDOWED_MERGE_MIN_IMPROVEMENT_RATIO * reference_energy
        ):
            advantage_samples += end - start

    # 合并后 clips 取并集，间隔 0.10 秒以内的小缝直接连起来
    intervals = merge_intervals(
        [(start, end) for start, end, _ in (*existing.clips, *candidate.clips)],
        max_gap_seconds=0.10,
    )
    confidence = max(existing.confidence, candidate.confidence)
    # 身份相关字段取两者中更“乐观”的一个，chosen 规则见各字段
    identity_scores = [
        value
        for value in (existing.identity_score, candidate.identity_score)
        if value is not None
    ]
    merged = _SpeechCandidate(
        audio=merged_audio,
        clips=tuple((start, end, confidence) for start, end in intervals),
        embedding=weighted_aggregate(
            [existing.embedding, candidate.embedding],
            [max(existing.duration, 0.01), max(candidate.duration, 0.01)],
        ),
        confidence=confidence,
        origins=tuple(dict.fromkeys((*existing.origins, *candidate.origins))),
        speaker_id=existing.speaker_id or candidate.speaker_id,
        display_name=existing.display_name or candidate.display_name,
        identity_score=max(identity_scores) if identity_scores else None,
        identity_ambiguous=(
            existing.identity_ambiguous or candidate.identity_ambiguous
        ),
        cluster_id=(
            existing.cluster_id
            if existing.cluster_id is not None
            else candidate.cluster_id
        ),
        cluster_similarity=max(
            [
                value
                for value in (
                    existing.cluster_similarity,
                    candidate.cluster_similarity,
                )
                if value is not None
            ],
            default=None,
        ),
        competitor_similarity=max(
            [
                value
                for value in (
                    existing.competitor_similarity,
                    candidate.competitor_similarity,
                )
                if value is not None
            ],
            default=None,
        ),
        crosstalk_gated_seconds=(
            existing.crosstalk_gated_seconds + candidate.crosstalk_gated_seconds
        ),
    )
    return merged, advantage_samples / sample_rate


def _window_candidate_quality(
    candidate: _SpeechCandidate,
    exclusive_energy_ratio: float,
) -> tuple[float, float, float, float]:
    """给出候选的排序键：综合质量、独占能量比、置信度、时长，越大越优先。

    综合质量 = 窗口证据 + 独占能量比 + 非负的 cluster silhouette 喵。
    """
    silhouette = candidate.cluster_silhouette
    return (
        (candidate.window_evidence or 0.0)
        + exclusive_energy_ratio
        + max(0.0, silhouette if silhouette is not None else 0.0),
        exclusive_energy_ratio,
        candidate.confidence,
        candidate.duration,
    )


def _frame_energies(
    candidates: Sequence[_SpeechCandidate],
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """按候选逐条算帧方差，返回 ``(方差矩阵, 帧起点, 帧长)``，单位均为采样点。

    候选为空或全空音频时返回空矩阵和空起点数组喵。
    """
    length = max((len(candidate.audio) for candidate in candidates), default=0)
    if length == 0:
        return (
            np.zeros((len(candidates), 0), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            0,
        )
    # 帧长由常量毫秒数换算，且不超过总长；hop 同样按常量换算
    frame_samples = min(
        length,
        max(1, round(_WINDOWED_GATING_ANCHOR_FRAME_MS * sample_rate / 1000.0)),
    )
    hop_samples = max(1, round(_WINDOWED_GATING_ANCHOR_HOP_MS * sample_rate / 1000.0))
    starts = list(range(0, max(1, length - frame_samples + 1), hop_samples))
    # 末尾再补一个能贴到结尾的帧，避免最后一段没有被任何帧覆盖
    last_start = length - frame_samples
    if starts[-1] != last_start:
        starts.append(last_start)
    starts_array = np.asarray(starts, dtype=np.int64)
    energies = np.zeros((len(candidates), len(starts)), dtype=np.float64)
    for row, candidate in enumerate(candidates):
        source = np.asarray(candidate.audio, dtype=np.float32).reshape(-1)
        centered = remove_dc(source)
        if len(centered) == length:
            audio = centered
        else:
            audio = np.zeros(length, dtype=np.float32)
            audio[: len(centered)] = centered
        energies[row] = _window_variances(audio, starts_array, frame_samples)
    return energies, starts_array, frame_samples


def _dominance_intervals(
    energies: np.ndarray,
    starts: np.ndarray,
    frame_samples: int,
    sample_rate: int,
    candidate_index: int,
) -> tuple[tuple[float, float], ...]:
    """找出指定候选能量压过所有对手（按 dB 阈值）的时间区间，单位为秒。

    结果会按常量合并相邻区间、剔除过短的段；没有占优帧时返回空元组喵。
    """
    row = energies[candidate_index]
    others = np.delete(energies, candidate_index, axis=0)
    rival_max = np.max(others, axis=0) if len(others) else np.zeros_like(row)
    # 把 dB 阈值换成功率倍率，能量需达到最强劲对手的这么多倍才算占优
    dominance_factor = 10.0 ** (_WINDOWED_GATING_DOMINANCE_DB / 10.0)
    # 本帧能量非零，且要么没有对手（对手能量≈0），要么压过对手 dominance_factor 倍
    active = (row > 1e-12) & (
        (rival_max <= 1e-12) | (row >= rival_max * dominance_factor)
    )
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return ()
    frame_intervals: list[tuple[float, float]] = []
    # 把连续的占优帧合成一段，帧不连续就收尾并开启新段
    run_start = int(indices[0])
    previous = run_start
    for raw_index in indices[1:]:
        index = int(raw_index)
        if index != previous + 1:
            frame_intervals.append(
                (
                    float(starts[run_start]) / sample_rate,
                    float(starts[previous] + frame_samples) / sample_rate,
                )
            )
            run_start = index
        previous = index
    frame_intervals.append(
        (
            float(starts[run_start]) / sample_rate,
            float(starts[previous] + frame_samples) / sample_rate,
        )
    )
    return tuple(
        merge_intervals(
            frame_intervals,
            max_gap_seconds=_WINDOWED_GATING_ANCHOR_MERGE_GAP_SECONDS,
            min_duration_seconds=_WINDOWED_GATING_ANCHOR_MIN_SECONDS,
        )
    )
