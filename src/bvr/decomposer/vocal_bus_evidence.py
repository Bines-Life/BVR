"""在保留现有音乐床的前提下替换混音对话时，要过的物理检查集合喵。

都是「能量占比」或「双人观测」之类的硬指标，因为这里动的是最终导出。
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles, stable_groups
from .speech_projection import project_speech
from .types import _SpeechCandidate


def _power(z: np.ndarray, rate: int, seconds: float = 0.32) -> np.ndarray:
    """把波形按 `seconds` 长度切块，返回每块的功率序列喵；末尾不足一块也会补齐。"""
    width = max(1, round(seconds * rate))
    return (np.pad(z, (0, -len(z) % width)).reshape(-1, width) ** 2).sum(1)


def weak_bed(mix: np.ndarray, bed: np.ndarray, rate: int) -> bool:
    """判断伴奏床相对混音是否弱到可以忽略，返回布尔值喵。

    总能量占比不超过 10%，且每一帧的占比也都不超过 22%（或 10% 的平均值）才算弱。
    """
    # 既要限制总能量，也要限制短暂尖峰；静音帧用同一套相对噪声门限，
    # 免得把分离器的拖尾当成音乐。
    if not len(mix) or len(bed) != len(mix):
        return False
    p, q = _power(mix, rate), _power(bed, rate)
    return bool(
        p.sum() > 1e-9
        and q.sum() <= 0.10**2 * p.sum()
        and np.all(q <= np.maximum(0.22**2 * p, 0.10**2 * p.mean()))
    )


def missing_activity(
    guides: list[_SpeechCandidate], parts: list[_SpeechCandidate], rate: int
) -> bool:
    """确认新结果确实补上了旧候选漏掉的说话人活动，返回布尔值喵。

    仅当同一时刻新结果有 2 人以上、而旧结果少于新结果时才算「有正向证据」，
    累计需达到 0.32 s。
    """
    # 说话人数固定时也可能恰好撞对，但两个轮次切片都把同一对同时说话的人
    # 放在一起就麻烦了。所以这里要求有「覆盖不足」的正向证据。
    def count(group):
        """按 40 ms 小窗统计每组轨在该窗同时活跃的条数喵。"""
        p = np.stack([_power(t.audio, rate, 0.04) for t in group])
        return (p > np.maximum(1e-10, 0.015 * p.max(axis=1, keepdims=True))).sum(0)

    actual = count(parts)
    previous = count(guides)
    disputed = (actual >= 2) & (previous < actual)
    width = max(1, round(0.04 * rate))
    # 每个小窗宽 width 个采样，最后一块若参与计数要减去补齐的 padding。
    padding = -len(parts[0].audio) % width
    samples = int(disputed.sum()) * width - int(disputed[-1]) * padding
    return samples >= 0.32 * rate


def matches_observation(
    mix: np.ndarray, tracks: list[_SpeechCandidate], views: list[np.ndarray], rate: int
) -> bool:
    """看是否至少有一组稳定视图能把轨投影回与观测一致的顺序喵。"""
    wave = np.stack([c.audio for c in tracks])
    return any(
        speaker_order(wave, np.stack(project_speech(mix, list(group), rate)), rate)
        is not None
        for group in stable_groups(views, mix, len(tracks), rate)
    )


def speaker_order(
    wave: np.ndarray, other: np.ndarray, rate: int
) -> tuple[int, ...] | None:
    """找一个全局排列，让 `wave` 与 `other` 逐轨高相关且没有局部换位喵。

    要求对角相关 >= 0.92、非对角 <= 0.20、且没有争议小窗；找不到返回 `None`。
    """
    # 全句只能有一个对应关系：中途换人就算否决。
    if wave.shape != other.shape or len(wave) < 2:
        return None
    den = np.outer(np.linalg.norm(wave, axis=1), np.linalg.norm(other, axis=1))
    aff = (wave @ other.T) / np.maximum(1e-12, den)
    # 人数最多就几位，直接枚举全排列最省事。
    for seq in permutations(range(len(wave))):
        match = aff[:, list(seq)]
        if (
            np.min(np.diag(match)) >= 0.92
            and np.max(abs(match[~np.eye(len(wave), dtype=bool)])) <= 0.20
            and not np.any(disputed_tiles(wave, other[list(seq)], rate))
        ):
            return seq
    return None


def quiet_mask(source: np.ndarray, rendered: np.ndarray, rate: int) -> bool:
    """判断保留下来的语音决定是否只是裁掉了噪声，而没删掉整句短语喵。

    被去掉的部分总能量不超过原信号的 0.25%，且每帧不超过 15%（或 3% 峰值）才放心。
    """
    signal = _power(source, rate, 0.04)
    removed = _power(source - rendered, rate, 0.04)
    return bool(
        signal.sum() > 1e-9
        and removed.sum() <= 0.05**2 * signal.sum()
        and np.all(removed <= np.maximum(0.15**2 * signal, 0.03**2 * signal.max()))
    )


def side_explained(
    side: np.ndarray, tracks: list[_SpeechCandidate], mix: np.ndarray, rate: int
) -> bool:
    """确认 side 通道的能量能由这些说话人轨 + 混音局部解释，返回布尔值喵。

    以 0.5 s 为块拟合最小二乘系数；side 能量本来就弱时直接放行。
    """
    # 被抵消掉的宽带音乐床在下混里可能听不见；但当 side 能量可观时，
    # 必须能在局部用这些说话人声像解释掉它。
    if len(side) != len(mix):
        return False
    if weak_bed(mix, side, rate):
        return True
    signals = np.stack([c.audio for c in tracks], axis=1)
    step = max(1, round(0.5 * rate))
    floor = 1e-8 + 0.001 * np.mean(mix**2)
    for i in range(0, len(side), step):
        x = signals[i : i + step]
        y = side[i : i + step]
        p = float(y @ y)
        m = mix[i : i + step]
        scale = max(float(m @ m), len(m) * floor)
        # 这一块的 side 能量不到混音能量的 0.25%，当作可忽略。
        if p < 0.05**2 * scale:
            continue
        # 系数夹在 [-1.2, 1.2] 之间，防止某个说话人被拟合成离谱的大增益。
        fit = np.linalg.lstsq(x, y, rcond=None)[0].clip(-1.2, 1.2)
        rem = y - x @ fit
        # 拟合残差超过 side 能量的 15%（再加底噪项），说明这段 side 无法被解释。
        if rem @ rem > 0.15**2 * p + 0.04**2 * scale:
            return False
    return True
