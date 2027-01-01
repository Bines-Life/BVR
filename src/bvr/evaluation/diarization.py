"""RTTM 解析、timeline 转区间以及 diarization 指标计算喵。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .._paths import io_path, raw_path
from .models import DiarizationMetrics, DiarizationTurn


def parse_rttm(path: Path | str) -> list[DiarizationTurn]:
    """读取 RTTM 文件里 `SPEAKER` 行，返回按 (start, end, speaker) 排好序的发言区间列表喵。"""
    turns = []
    for raw in io_path(raw_path(path)).read_text(encoding="utf-8-sig").splitlines():
        # 跳过空行和 # 开头的注释行
        if not raw.strip() or raw.startswith("#"):
            continue
        parts = raw.split()
        # 字段不足 8 个或不是 SPEAKER 记录的直接无视
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        start = float(parts[3])
        duration = float(parts[4])
        speaker = parts[7]
        # 零时长或负时长的区间没有意义
        if duration > 0:
            turns.append(
                DiarizationTurn(start=start, end=start + duration, speaker=speaker)
            )
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def timeline_to_turns(project: dict[str, Any]) -> list[DiarizationTurn]:
    """把工程 timeline 里 `kind == "speech"` 的 track 展平成 diarization 区间列表，说话人记作 track_id。"""
    turns = []
    for track in project.get("tracks", []):
        if track.get("kind") != "speech":
            continue
        speaker = str(track.get("track_id"))
        for clip in track.get("clips", []):
            # timeline 用毫秒，这里换成秒
            start = float(clip["start_ms"]) / 1000.0
            end = float(clip["end_ms"]) / 1000.0
            if end > start:
                turns.append(DiarizationTurn(start=start, end=end, speaker=speaker))
    return sorted(turns, key=lambda item: (item.start, item.end, item.speaker))


def diarization_metrics(
    reference: Sequence[DiarizationTurn],
    hypothesis: Sequence[DiarizationTurn],
    *,
    step: float = 0.01,
    collar: float = 0.0,
    ignore_overlap: bool = False,
    ignored_intervals: Sequence[tuple[float, float]] = (),
) -> DiarizationMetrics:
    """按帧中心打分计算 DER / JER 等指标，`collar` 是每个边界两侧各排除的半径（秒）。

    JER 只在“被计分的帧上仍有参考说话人活跃”的那些参考说话人上取平均；如果没有这样的参考说话人，
    只要被计分帧上系统说话就算 JER=1，否则为 0。报告里的说话人数是排除之前的原始输入数量。
    `track_purity` 取每条输出 track 与其最佳单条参考轨的重叠比例再平均，
    `track_completeness` 反过来取每条参考说话人与最佳单条输出 track 的重叠再平均；
    这两个指标一起用就能看出匿名说话人被合并或拆开的情况喵。
    """
    if step <= 0 or collar < 0:
        raise ValueError("step 必须为正数，collar 不能为负")
    # 忽略区间的起点截到 >=0，再丢掉长度为 0 的退化区间
    raw_ignored = [
        (max(0.0, float(start)), float(end)) for start, end in ignored_intervals
    ]
    if any(end < start for start, end in raw_ignored):
        raise ValueError("ignored_intervals 不能包含负区间")
    ignored = [(start, end) for start, end in raw_ignored if end > start]
    # 参考和假设里最晚的结束时间就是评测时间轴的右端
    max_end = max(
        [0.0] + [turn.end for turn in reference] + [turn.end for turn in hypothesis]
    )
    if max_end <= 0:
        # 两边都没东西：指标全零，purity/completeness 按约定视作完美
        return DiarizationMetrics(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            collar,
            step,
            speaker_count_error=0,
            speaker_count_exact=True,
            track_purity=1.0,
            track_completeness=1.0,
        )
    frame_count = math.ceil(max_end / step)
    # 帧中心 = (i + 0.5) * step，用中心点判定活跃可以避开端点归属的歧义
    centers = (np.arange(frame_count, dtype=np.float64) + 0.5) * step

    def times(turns: Sequence[DiarizationTurn]) -> np.ndarray:
        """把区间列表整理成 (n, 2) 的起止时间矩阵，空列表也保持二维形状喵。"""
        endpoints = [(turn.start, turn.end) for turn in turns]
        return np.asarray(endpoints, dtype=np.float64).reshape(-1, 2)

    ref_times = times(reference)
    # searchsorted 把每个端点映射到帧中心下标，后续全靠这些下标切分
    ref_bounds = centers.searchsorted(ref_times)
    hyp_bounds = centers.searchsorted(times(hypothesis))
    # collar 覆盖每个端点的 ±collar 范围；没有 collar 时给空数组占位
    collar_times = ref_times.ravel() if collar > 0 else np.empty(0)
    collar_starts = centers.searchsorted(collar_times - collar)
    collar_ends = centers.searchsorted(collar_times + collar, side="right")
    ignored_times: np.ndarray = (
        np.asarray(ignored, dtype=np.float64).reshape(-1, 2)
        if ignored
        else np.empty((0, 2), dtype=np.float64)
    )
    ignored_bounds = centers.searchsorted(ignored_times)
    # 所有端点把时间轴切成若干“活动状态不变”的小段，逐段加权即可精确积分
    edges = np.unique(
        np.concatenate(
            (
                [0, frame_count],
                ref_bounds.ravel(),
                hyp_bounds.ravel(),
                collar_starts,
                collar_ends,
                ignored_bounds.ravel(),
            )
        )
    )
    weights = np.diff(edges)

    def activity(turns: Sequence[DiarizationTurn], bounds: np.ndarray) -> np.ndarray:
        """构造 (说话人数, 段数) 的布尔活跃矩阵，第 i 行对应第 i 个排序后的说话人喵。"""
        speakers = sorted({turn.speaker for turn in turns})
        indices = {speaker: index for index, speaker in enumerate(speakers)}
        active = np.zeros((len(speakers), weights.size), dtype=bool)
        for turn, (start, end) in zip(turns, edges.searchsorted(bounds)):
            active[indices[turn.speaker], start:end] = True
        return active

    ref_active = activity(reference, ref_bounds)
    hyp_active = activity(hypothesis, hyp_bounds)
    ref_count = ref_active.sum(axis=0)
    hyp_count = hyp_active.sum(axis=0)
    # 落在 collar 范围内的小段权重清零，等价于忽略边界附近的判定
    collar_ranges = zip(
        edges.searchsorted(collar_starts), edges.searchsorted(collar_ends)
    )
    for start, end in collar_ranges:
        weights[start:end] = 0
    # ignored_intervals 同理，整段不计分
    ignored_ranges = zip(
        edges.searchsorted(ignored_bounds[:, 0]),
        edges.searchsorted(ignored_bounds[:, 1]),
    )
    for start, end in ignored_ranges:
        weights[start:end] = 0
    # ignore_overlap 打开时，重叠说话人（参考人数 > 1）的段也不计分
    if ignore_overlap:
        weights[ref_count > 1] = 0

    ref_weighted = ref_active * weights
    # overlap[i, j] 是参考说话人 i 与系统说话人 j 的重叠帧数（已加权）
    overlap = ref_weighted @ hyp_active.T
    ref_durations = ref_weighted.sum(axis=1)
    hyp_durations = hyp_active @ weights
    # 匈牙利算法求一一匹配，让重叠总量最大
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    matched_units = overlap[rows, cols].sum()
    # 漏检 = 参考有、系统没有；虚警 = 系统有、参考没有；混淆 = 两边都有但配对错了
    missed_units = np.maximum(ref_count - hyp_count, 0) @ weights
    false_alarm_units = np.maximum(hyp_count - ref_count, 0) @ weights
    confusion_units = np.minimum(ref_count, hyp_count) @ weights - matched_units
    # 分母至少为 1，防止全空输入时除零
    denominator = max(1, int(ref_durations.sum()))
    der = (missed_units + false_alarm_units + confusion_units) / denominator
    miss_rate = missed_units / denominator
    false_alarm_rate = false_alarm_units / denominator
    confusion_rate = confusion_units / denominator

    # 只在有计分时长的参考说话人上算 JER，逐对算 Jaccard 后再做最优匹配
    scored_refs = ref_durations > 0
    if scored_refs.any():
        intersection = overlap[scored_refs]
        union = ref_durations[scored_refs, None] + hyp_durations - intersection
        jaccard = intersection / union
        rows, cols = linear_sum_assignment(jaccard, maximize=True)
        jer = 1.0 - jaccard[rows, cols].sum() / np.count_nonzero(scored_refs)
    else:
        # 没有可计分的参考说话人：有系统说话就记 1，否则 0
        jer = float(hyp_durations.any())

    reference_count = ref_active.shape[0]
    hypothesis_count = hyp_active.shape[0]
    speaker_count_error = abs(reference_count - hypothesis_count)
    speaker_count_exact = speaker_count_error == 0
    active_reference = ref_durations > 0
    active_hypothesis = hyp_durations > 0
    if active_reference.any() and active_hypothesis.any():
        # 每条系统 track 取与单条参考说话人的最大重叠，除以自身时长
        track_purity = float(
            np.mean(
                [
                    float(np.max(overlap[:, index])) / hyp_durations[index]
                    for index in np.flatnonzero(active_hypothesis)
                ]
            )
        )
        track_completeness = float(
            np.mean(
                [
                    float(np.max(overlap[index, :])) / ref_durations[index]
                    for index in np.flatnonzero(active_reference)
                ]
            )
        )
    elif not active_reference.any() and not active_hypothesis.any():
        # 两边在计分区间里都没声音，按约定算满分
        track_purity = 1.0
        track_completeness = 1.0
    else:
        # 只有一边有声音，能测的都测不到，直接记 0
        track_purity = 0.0
        track_completeness = 0.0

    return DiarizationMetrics(
        der=float(der),
        jer=float(jer),
        miss_rate=float(miss_rate),
        false_alarm_rate=float(false_alarm_rate),
        confusion_rate=float(confusion_rate),
        reference_speaker_count=reference_count,
        hypothesis_speaker_count=hypothesis_count,
        collar=float(collar),
        step=float(step),
        speaker_count_error=speaker_count_error,
        speaker_count_exact=speaker_count_exact,
        track_purity=track_purity,
        track_completeness=track_completeness,
    )
