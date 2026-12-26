"""为「把原来分开的轨道重新拼起来」提供局部波形与身份证据喵。"""

from __future__ import annotations

from itertools import permutations
from math import ceil

import numpy as np

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .context import _DecomposerContext


def _tiles(audio: np.ndarray, width: int) -> np.ndarray:
    """在末尾补零到 width 的整数倍，再切成 (块数, width) 的矩阵喵。"""
    return np.pad(audio, (0, -len(audio) % width)).reshape(-1, width)


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐行计算 a 与 b 对应块的余弦相似度，分母下限取 1e-12 防止除零喵。"""
    return (a * b).sum(1) / np.maximum(
        1e-12, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def complementary(group: list[np.ndarray], source: np.ndarray, rate: int) -> bool:
    """检查 group 相加是否恰好补成 source，返回是否互补喵。

    带音色染色（colored）的片段即使标量投影失败，也可能是互补的。
    """
    summed = sum(group, start=np.zeros_like(source))
    # 总和与 source 的范数差先卡在 20% 以内，太离谱就不必往下算了。
    if np.linalg.norm(summed - source) > 0.20 * np.linalg.norm(source):
        return False
    width = round(0.24 * rate)
    total, target = _tiles(summed, width), _tiles(source, width)
    # 光看总和好是不够的：两个片段若反相抵消，可能藏着一个额外声源。
    # 所以有声块上出现破坏性干涉就要拒绝。
    powers = np.stack([(_tiles(a, width) ** 2).sum(1) for a in group])
    audible = (
        powers > np.maximum(1e-10, 0.01 * powers.max(axis=1, keepdims=True))
    ).any(axis=0)
    if np.any((total**2).sum(1)[audible] < 0.75 * powers.sum(0)[audible]):
        return False
    # 有声块上总和必须和 source 方向一致（余弦 >= 0.85）。
    norm = np.linalg.norm(total, axis=1)
    active = norm > max(1e-8, 0.10 * norm.max())
    if not active.any() or np.any(_cosines(total, target)[active] < 0.85):
        return False
    # 每个片段也要跟「source 减去其他片段」对得上（余弦 >= 0.35）。
    for part in group:
        tile = _tiles(part, width)
        norm = np.linalg.norm(tile, axis=1)
        active = norm > max(1e-8, 0.12 * norm.max())
        if not active.any() or np.any(
            _cosines(tile, target - total + tile)[active] < 0.35
        ):
            return False
    return True


def same_talker(
    engine: _DecomposerContext,
    group: list[np.ndarray],
    source: np.ndarray,
    rivals: list[np.ndarray],
    tight_sum: bool,
) -> bool:
    """判断 group 里各片段是否属于同一位说话人，返回是否通过喵。"""
    # 比较由不同片段主导的互不重叠片段。没有独立文字的短片段可以只提供
    # 互补能量；但孤零零的短词若没有身份证据，可能是第三个人，必须否决合并。
    rate = engine.sample_rate
    width = round(0.10 * rate)
    target = _tiles(source, width)
    power = np.stack([(_tiles(a, width) ** 2).sum(1) for a in group])
    total = power.sum(0)
    source_power = (target**2).sum(axis=1)
    vectors = []
    for p in power:
        active = p > max(1e-10, 0.02 * p.max())
        # 旧片段里可能既有已识别的短语，也有丢失的词。给身份采样时
        # 排除 source 静音的块，但不能因此把那个词从导出工程里悄悄抹掉。
        if np.any(active & (source_power < 0.10 * p)):
            return False
        owned = active & (p > 0.58 * total) & (source_power > width * 1e-5)
        samples = target[owned].ravel()
        # 主导样本不足 0.6 秒：只有在 tight_sum 为真且没有哪个片段占了超过 90%
        # 的能量占比时才允许跳过，否则样本不够判断身份。
        if len(samples) < 0.6 * rate:
            if not tight_sum or np.any(active & (p > 0.90 * total)):
                return False
            continue
        vectors.append(
            _embed_engine_bounded(engine, normalize_level(samples), rate)
        )
    # 至少要有两个独立的身份向量，否则谈不上交叉验证。
    if len(vectors) < 2:
        return False
    for a, b in permutations(vectors, 2):
        score, _, margin = engine._target_match(a, b, rivals)
        if not engine._match_passes_consistency(score, margin):
            return False
    return True


def single_voices(engine: _DecomposerContext, signals: list[np.ndarray]) -> bool:
    """确认每条 signal 在 sliding window 里都只检测到一个声音，返回是否全部通过喵。"""
    diarizer = engine._diarizer
    if diarizer is None:
        return False
    n, rate = len(signals[0]), engine.sample_rate
    width = min(8 * rate, n)
    heard = np.zeros(len(signals), dtype=bool)
    # 最后一个窗口也要拿到完整上下文。槽位编号只在单个窗口内有意义，
    # 跨窗口只比较时长，绝不比较 ID。
    for start in np.linspace(0, n - width, 1 + ceil((n - width) / (6 * rate))).astype(
        int
    ):
        data = diarizer.local_activity(
            [normalize_level(x[start : start + width]) for x in signals], 0
        )
        if data is None:
            return False
        rows, _, hop = data
        durations = np.sort(rows.sum(axis=1) * hop, axis=1)
        # 次长活动超过 max(0.10 秒, 4% 主活动) 就意味着这个窗口里有第二个人。
        if durations.shape[1] < 2 or np.any(
            durations[:, -2] > np.maximum(0.10, 0.04 * durations[:, -1])
        ):
            return False
        heard |= durations[:, -1] >= 0.6
    return bool(heard.all())
