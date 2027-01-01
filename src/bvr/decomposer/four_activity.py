"""要求导出的各条人声及其两两组合上都存在重叠且彼此不同的语音活动喵。"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..audio import normalize_level
from ..separation.pair_activity import valid_pair_activity
from .activity_identity import _positions, holds_identity
from .context import _DecomposerContext
from .replacement_guards import anonymous_group
from .types import _SpeechCandidate


def explains(audio: np.ndarray, signals: np.ndarray, rate: int) -> bool:
    """检查 signals 相加后能否逐块解释 audio，返回残差是否足够小喵。"""
    count = max(1, round(len(audio) / (0.32 * rate)))

    # 等长切块，这样合成时的淡出只会落在正常大小的观测窗内，
    # 哪怕文件正好在块边界后一点点结束。
    def energy(x: np.ndarray) -> np.ndarray:
        """把信号均匀切成 count 块，返回每块的能量。"""
        return np.asarray([v @ v for v in np.array_split(x, count)])

    power = energy(audio)
    remainder = energy(audio - signals.sum(0))
    # 总残差 < 2% 且每块残差 < 9% 的对应能量，才算解释得动。
    return bool(
        remainder.sum() < 0.02 * power.sum()
        and np.all(remainder < 0.09 * np.maximum(power, 0.01 * power.max()))
    )


def _simultaneous_samples(
    first: np.ndarray, second: np.ndarray, shared: np.ndarray, rate: int
) -> int:
    """两路逐采样相对功率的较小值，不能靠交替发言在长窗中凑出重叠。"""
    common = np.minimum(first, second)
    common[~shared] = 0
    # 10 ms 内平均以容忍过零点。单点最多贡献峰值功率，脉冲不能填满一窗。
    starts = np.arange(0, len(common), round(0.01 * rate))
    active = np.add.reduceat(np.minimum(common, 1), starts) > 0.01 * np.diff(
        np.r_[starts, len(common)]
    )
    # 仅计交集内两人确实有声的采样，沿用语音保护的 -40 dB 功率下限。
    counts = np.add.reduceat(common > 1e-4, starts, dtype=np.intp)
    return int(counts[active].sum())


def _pairs_supported(
    y: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    hop: float,
    rate: int,
    *,
    shared: np.ndarray | None = None,
    centered: np.ndarray | None = None,
) -> bool:
    """核对 VAD 标签里单人轨和每个两人组合轨的活动是否符合预期喵。"""
    count = len(y)
    pairs = list(combinations(range(count), 2))
    # 标签布局必须是：混音 1 条 + 单轨 count 条 + 两两组合 len(pairs) 条。
    if (
        labels.ndim != 3
        or labels.shape[:2] != (1 + count + len(pairs), len(centers))
        or not len(centers)
        or labels.shape[2] < 2
    ):
        return False
    singles = labels[1 : 1 + count]
    durations = np.sort(singles.sum(axis=1) * hop, axis=1)
    # 每条单轨都要有一段 >= 0.6 秒的主活动，且次长活动 <= 0.10 秒。
    if np.any(durations[:, -1] < 0.6) or np.any(durations[:, -2] > 0.10):
        return False
    # VAD 会在音节之间拖尾，所以要在两个导出说话人都确实有能量的时刻
    # 检查是否同时出现语音，每一对都要满足。
    positions = np.clip(
        centers[:, None] + np.arange(-rate // 40, rate // 40 + 1, 4),
        0,
        y.shape[1] - 1,
    )
    power = np.mean(y[:, positions] ** 2, axis=-1)
    audible = (power > 0.01 * power.max(axis=1, keepdims=True)) & (singles.sum(-1) == 1)
    if shared is not None:
        if centered is None:
            return False
        # 直流偏置可能在原轨造成伪重叠，去均值也可能填满原本的零。
        # 同一采样点只取原声与送入活动模型的信号都能证实的功率。
        relative = np.full(y.shape, np.inf)
        centered_power = np.mean(centered[:, positions] ** 2, axis=-1)
        for waveform, frames in ((y, power), (centered, centered_power)):
            peaks = frames.max(axis=1, keepdims=True)
            if not np.isfinite(peaks).all() or np.any(peaks <= 0):
                return False
            data = np.square(waveform, dtype=np.float64) / peaks
            np.minimum(relative, data, out=relative)
        primary = np.argmax(singles.sum(axis=1), axis=1)
    for k, (i, j) in enumerate(pairs):
        both = audible[i] & audible[j]
        # 混音和该 pair 的标签都要同时给出 >= 2 个声源，才算真重叠。
        evidence = (
            both & (labels[0].sum(-1) >= 2) & (labels[1 + count + k].sum(-1) >= 2)
        )
        if evidence.sum() * hop < 0.32 or evidence.sum() < 0.70 * both.sum():
            return False
        if shared is not None:
            # 不同推理的槽号可以变化，只在原采样时钟上求同一对子轨的交集。
            evidence &= (singles[i, :, primary[i]] != 0) & (
                singles[j, :, primary[j]] != 0
            )
            mask = np.zeros(y.shape[1], dtype=bool)
            mask[_positions(y.shape[1], centers[evidence], round(rate * hop))] = True
            shared[k] &= mask
            if (
                _simultaneous_samples(relative[i], relative[j], shared[k], rate)
                < 0.32 * rate
            ):
                return False
    return True


def supports_activity(
    engine: _DecomposerContext,
    mix: np.ndarray,
    candidates: list[_SpeechCandidate],
    *,
    check_embedding: bool = True,
    strict: bool = False,
) -> bool:
    """用 diarizer 的本地活动检测验证候选们的重叠语音，并可选核对声纹喵。"""
    diarizer = engine._diarizer
    if diarizer is None or (
        strict
        and (
            len(candidates) not in (4, 5)
            or not anonymous_group(engine, mix, candidates)
        )
    ):
        return False
    y = np.stack([c.audio for c in candidates])
    pairs = combinations(range(len(y)), 2)
    # 一次送入混音、所有单轨以及所有两人组合，各做归一化。
    clips = [normalize_level(v) for v in (mix, *y, *(y[i] + y[j] for i, j in pairs))]
    rate = engine.sample_rate
    shared = centered = None
    if strict:
        if any(not np.isfinite(a).all() or not np.any(a) for a in clips):
            return False
        centered = np.stack(clips[1 : 1 + len(y)])
        shared = np.ones((len(clips) - len(y) - 1, len(mix)), dtype=bool)
    # 0 和 0.8 秒两个 offset 都要通过，避免偏移带来的偶然结果。
    for offset in (0, round(0.8 * rate)):
        data = diarizer.local_activity(clips, offset)
        if data is None or (
            strict and not valid_pair_activity(data, len(clips), len(mix), offset)
        ):
            return False
        labels, centers, hop = data
        if strict:
            centers = centers.astype(np.intp, copy=False)
        if not _pairs_supported(
            y, labels, centers, hop, rate, shared=shared, centered=centered
        ):
            return False
        # 声纹身份只在第一个 offset 上核对一次，省点时间。
        if (
            check_embedding
            and offset == 0
            and not holds_identity(
                engine, candidates, labels[1 : 1 + len(y)], centers, hop, strict=strict
            )
        ):
            return False
    return True
