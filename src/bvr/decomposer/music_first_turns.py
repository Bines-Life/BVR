"""Music-first 路线的 turn 切分与 masking 工具函数喵。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.signal import find_peaks

from ..audio import rms_dbfs
from ..config import EngineConfig
from ..embedding import (
    SpeakerEmbedder,
    extract_windows,
    l2_normalize,
    weighted_aggregate,
)
from ..errors import BvrError
from ..separation import DiarizationSegment
from .audio_ops import _AUDIO_CHUNK_SAMPLES, _fade_regions
from .constants import (
    _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
    _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
    _MUSIC_FIRST_SPLIT_MAX_CANDIDATES,
    _MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB,
    _MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS,
    _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS,
    _MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS,
    _MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS,
    _MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS,
)
from .types import _ClassifiedVocalRegion


def _similarity_speaker_groups(
    embeddings: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    similarity_threshold: float,
    max_speakers: int,
    target_speakers: int,
) -> list[list[int]]:
    """带明确相似度下限的 average-linkage 聚类，返回下标分组列表喵。

    target_speakers 只会限制本来就切得太碎的划分，绝不会在独立 turn 不够多时
    凭空造出一个新说话人。
    """
    if not embeddings or len(embeddings) != len(weights):
        return []
    # 每次都找质心最相似的两组来合并，直到没人过阈值、也没超上限为止喵。
    normalized = [l2_normalize(item) for item in embeddings]
    members = [[index] for index in range(len(normalized))]
    centroids = [item.astype(np.float64) for item in normalized]
    totals = [max(1e-6, float(item)) for item in weights]
    while len(members) > 1:
        best_pair: tuple[int, int] | None = None
        best_similarity = -2.0
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                similarity = float(np.dot(centroids[left], centroids[right]))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pair = (left, right)
        # 三种情况必须继续合并：相似度过阈值、组数超过 max_speakers、或超过目标人数。
        must_merge = (
            best_similarity >= similarity_threshold
            or len(members) > max_speakers
            or (target_speakers > 0 and len(members) > target_speakers)
        )
        if best_pair is None or not must_merge:
            break
        left, right = best_pair
        # 按权重把两个质心加权相加再重新归一化，就是新的组质心喵。
        combined = centroids[left] * totals[left] + centroids[right] * totals[right]
        totals[left] += totals[right]
        centroids[left] = combined / max(1e-12, float(np.linalg.norm(combined)))
        members[left].extend(members[right])
        del members[right]
        del centroids[right]
        del totals[right]
    return sorted(
        (sorted(group) for group in members),
        key=lambda group: group[0],
    )


def _has_speaker_overlap(
    segments: Sequence[DiarizationSegment], minimum_overlap: float
) -> bool:
    """不同 speaker 的片段重叠时长达到 minimum_overlap 时返回 True 喵。"""
    ordered = sorted(segments, key=lambda item: item.start)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            # 已按起点排好序，后面更不可能和 left 重叠，直接 break 省点力气。
            if right.start >= left.end:
                break
            if left.speaker == right.speaker:
                continue
            if (
                min(left.end, right.end) - max(left.start, right.start)
                >= minimum_overlap
            ):
                return True
    return False


def _signal_residual_ratio(source: np.ndarray, extracted: np.ndarray) -> float:
    """返回未被提取部分相对期望语音信号的残差比例喵。"""
    # 形状对不上根本没法比，按最坏情况返回 1.0。
    if np.shape(source) != np.shape(extracted):
        return 1.0
    expected = np.asarray(source).reshape(-1)
    actual = np.asarray(extracted).reshape(-1)
    expected_energy = 0.0
    difference_energy = 0.0
    for start in range(0, len(expected), _AUDIO_CHUNK_SAMPLES):
        end = start + _AUDIO_CHUNK_SAMPLES
        left = np.asarray(expected[start:end], dtype=np.float64)
        right = np.asarray(actual[start:end], dtype=np.float64)
        expected_energy += float(np.dot(left, left))
        difference = left - right
        difference_energy += float(np.dot(difference, difference))
    # 原信号几乎为零时，残差比例无从谈起，直接当作 0。
    if expected_energy <= 1e-24:
        return 0.0
    return float(np.sqrt(difference_energy / expected_energy))


def _mask_music_first_turn(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    active_start: float,
    active_end: float,
    start: float,
    end: float,
    fade_ms: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """先把它在伴奏上的投影减掉，再 mask 出这一个 speech turn 喵。

    Spleeter 偶尔会在 vocal stem 里留下一点音乐床。把这一分量投影出去，对普通
    语音来说 turn 的 RMS 变化远不到十分之一分贝，却能把相关的音乐从渲染出的
    speech track 里去掉。补偿是有界的；伴奏本身可忽略或者大到不合理时直接跳过。
    """
    first = max(0, min(len(vocals), round(start * sample_rate)))
    last = max(first, min(len(vocals), round(end * sample_rate)))
    # 区间退化成一个点甚至反了，就返回全零和空 slice，别硬算。
    if last <= first:
        empty = np.zeros(len(vocals), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.float32), 0.0
    active_first = max(first, min(last, round(active_start * sample_rate)))
    active_last = max(active_first, min(last, round(active_end * sample_rate)))
    alpha = 0.0
    # 只用 active 区间来估投影系数 alpha，边界外的样本不参与。
    if active_last > active_first:
        active_vocals = vocals[active_first:active_last].astype(np.float64)
        active_music = accompaniment[active_first:active_last].astype(np.float64)
        denominator = float(np.dot(active_music, active_music))
        music_level = rms_dbfs(accompaniment[active_first:active_last])
        # 伴奏低到 -55 dBFS 以下就不用补偿了；|alpha| 超过 0.25 说明伴奏异常主导，也不信喵。
        if denominator > 1e-12 and music_level is not None and music_level >= -55.0:
            candidate_alpha = float(np.dot(active_vocals, active_music) / denominator)
            if np.isfinite(candidate_alpha) and abs(candidate_alpha) <= 0.25:
                alpha = candidate_alpha
    cleaned = np.zeros_like(vocals, dtype=np.float32)
    # alpha 为 0 时直接拷原 vocal slice，省一次浮点运算。
    if alpha == 0.0:
        cleaned[first:last] = vocals[first:last]
    else:
        cleaned[first:last] = (
            vocals[first:last].astype(np.float64)
            - alpha * accompaniment[first:last].astype(np.float64)
        ).astype(np.float32)
    masked = _fade_regions(cleaned, sample_rate, [(start, end)], fade_ms=fade_ms)
    return masked, masked[first:last], alpha


def _clean_music_first_segment(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    first: int,
    last: int,
) -> np.ndarray:
    """把一小段 vocal 朝局部相关的伴奏方向做一次投影，返回清理后的片段喵。"""
    vocal_slice = np.asarray(vocals[first:last], dtype=np.float64)
    music_slice = np.asarray(accompaniment[first:last], dtype=np.float64)
    denominator = float(np.dot(music_slice, music_slice))
    # 伴奏能量几乎为零或片段为空就直接原样返回，不然 alpha 会爆炸喵。
    if denominator <= 1e-12 or len(vocal_slice) == 0:
        return vocal_slice.astype(np.float32)
    alpha = float(np.dot(vocal_slice, music_slice) / denominator)
    # 投影系数夹在 [-0.25, 0.25]，只做小幅修正，大改动一律不认。
    alpha = float(np.clip(alpha, -0.25, 0.25))
    return (vocal_slice - alpha * music_slice).astype(np.float32)


def _split_music_first_speech_regions(
    regions: Sequence[tuple[_ClassifiedVocalRegion, float, float]],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    embedder: SpeakerEmbedder,
    engine_config: EngineConfig,
    sample_rate: int,
    *,
    similarity_threshold: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """把被残留音乐连成一片的长 speech 段按说话人变化重新切开喵。

    能量谷底只用来提出候选边界；只有在边界前后分别算出的 embedding 相似度
    低于说话人相似度阈值时才接受，这样同一个说话人句中的普通停顿就能保住。
    """
    result: list[tuple[_ClassifiedVocalRegion, float, float]] = []
    # 能量谷底检测用的窗长和步长，换算出采样点。
    window_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS * sample_rate),
    )
    hop_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS * sample_rate),
    )
    for region, start, end in regions:
        duration = end - start
        # 太短的区间切了也没意义，至少要能容纳两个 min turn 长度喵。
        if duration < max(
            _MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS,
            _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS * 2.0,
        ):
            result.append((region, start, end))
            continue
        region_first = max(0, min(len(vocals), round(start * sample_rate)))
        region_last = max(
            region_first,
            min(len(vocals), round(end * sample_rate)),
        )
        if region_last - region_first < window_samples:
            result.append((region, start, end))
            continue
        centers: list[float] = []
        levels: list[float] = []
        # 滑窗扫一遍，每窗先去掉伴奏投影，再记下 dB 电平和窗口中心时间喵。
        for offset in range(
            region_first,
            region_last - window_samples + 1,
            hop_samples,
        ):
            cleaned = _clean_music_first_segment(
                vocals,
                accompaniment,
                offset,
                offset + window_samples,
            )
            mean_square = float(np.mean(cleaned.astype(np.float64) ** 2))
            levels.append(10.0 * np.log10(max(mean_square, 1e-24)))
            centers.append((offset + window_samples / 2.0) / sample_rate)
        # 少于 3 个点根本找不到像样的谷底，原样保留。
        if len(levels) < 3:
            result.append((region, start, end))
            continue
        level_array = np.asarray(levels, dtype=np.float64)
        # 谷底之间的最小间距，按秒换算成帧数，至少 1 帧。
        minimum_distance = max(
            1,
            round(
                _MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS
                / (hop_samples / sample_rate)
            ),
        )
        # 对 -levels 找峰就等于找能量谷底；prominence 至少要达到 dB 阈值喵。
        peak_indices, _ = find_peaks(
            -level_array,
            distance=minimum_distance,
            prominence=_MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB,
        )
        # 谷底按电平从低到高排，只保留两侧都留得出一个 min turn 的，再截断数量。
        candidates = sorted(
            (
                (float(level_array[index]), float(centers[index]))
                for index in peak_indices
                if centers[index] - start >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                and end - centers[index] >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
            ),
            key=lambda item: item[0],
        )[:_MUSIC_FIRST_SPLIT_MAX_CANDIDATES]
        accepted: list[tuple[float, float]] = []
        for _, center in candidates:
            # 边界两侧各让出 edge guard，再各自取一段 context 做说话人比较喵。
            left_end = max(
                start,
                center - _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            left_start = max(
                start,
                left_end - _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            right_start = min(
                end,
                center + _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            right_end = min(
                end,
                right_start + _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            if left_end <= left_start or right_end <= right_start:
                continue
            left_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(left_start * sample_rate),
                round(left_end * sample_rate),
            )
            right_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(right_start * sample_rate),
                round(right_end * sample_rate),
            )
            try:
                # 两侧分别抽窗求 embedding，相似度低于阈值才说明真的换了人喵。
                left_windows = extract_windows(
                    embedder,
                    left_audio,
                    engine_config,
                )
                right_windows = extract_windows(
                    embedder,
                    right_audio,
                    engine_config,
                )
                if not left_windows or not right_windows:
                    continue
                left_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in left_windows],
                        [item.weight for item in left_windows],
                    )
                )
                right_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in right_windows],
                        [item.weight for item in right_windows],
                    )
                )
                similarity = float(np.dot(left_embedding, right_embedding))
            except (BvrError, OSError, RuntimeError, ValueError):
                continue
            if similarity < similarity_threshold:
                accepted.append((similarity, center))
        # 按相似度从低到高收边界，并且每个新边界都要离已有边界至少一个 min turn。
        boundaries: list[float] = [start]
        for _, center in sorted(accepted):
            if (
                all(
                    abs(center - existing) >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                    for existing in boundaries
                )
                and end - center >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
            ):
                boundaries.append(center)
        boundaries.append(end)
        boundaries.sort()
        # 相邻边界两两成对，产出切好的子区间；每一段都带 region 的替换副本。
        for left, right in pairwise(boundaries):
            result.append(
                (
                    replace(region, start=left, end=right),
                    left,
                    right,
                )
            )
    return result
