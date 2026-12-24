"""只保留高频段里在原混音和「移除每个对手」场景下都有支持的语音喵。"""

from __future__ import annotations

from itertools import combinations, permutations

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..separation.wideband import WidebandSeparator


def _spec(x):
    """做 512 点 STFT（重叠 384 点）并返回复数频谱喵。"""
    return stft(x, nperseg=512, noverlap=384)[2]


def _wave(x, n):
    """把频谱逆变换回波形，截到前 `n` 个采样并转成 float32 喵。"""
    return istft(x, nperseg=512, noverlap=384)[1][..., :n].astype(np.float32)


def _smooth(x):
    """在最后两个维度上做 3×5 的均匀滤波平滑，前面的维度保持不变喵。"""
    return uniform_filter(x, size=(1,) * (x.ndim - 2) + (3, 5))


def _order(anchors, outputs, whole):
    """找出使最差相关度最大的匹配排列；不满足阈值就返回 None 喵。"""
    norms = np.outer(np.linalg.norm(anchors, axis=1), np.linalg.norm(outputs, axis=1))
    corr = (anchors @ outputs.T) / np.maximum(1e-12, norms)
    # 枚举排列，选「最小逐项相关度」最大的那个匹配
    order = max(
        permutations(range(len(outputs)), len(anchors)),
        key=lambda o: min(corr[i, j] for i, j in enumerate(o)),
    )
    for i, j in enumerate(order):
        rivals = np.abs(np.delete(corr[i], j))
        # whole 模式要求更严：相关度 >=0.88、对手 <=0.20 且领先 >=0.15
        if corr[i, j] < (0.88 if whole else 0.78) or (
            (whole and rivals.max() > 0.20) or corr[i, j] - rivals.max() < 0.15
        ):
            return None
    return list(order)


def supported_bands(
    mix: np.ndarray, sources: list[np.ndarray], witness: WidebandSeparator, rate: int
) -> np.ndarray | None:
    """返回三路源波形，把有争议的高频能量留在 residual 里喵。"""
    n = len(mix)
    mix_spec, base = _spec(mix), _spec(np.stack(sources))
    # 在 8 kHz 分离器实测通带顶部做渐变，3.2k～3.8k 间过渡
    high = np.clip((np.arange(len(mix_spec)) * rate / 512 - 3200) / 600, 0, 1)[:, None]
    low = _wave((1 - high) * base, n)
    power = np.maximum(1e-12, _smooth(np.abs(mix_spec) ** 2))
    # 上下文：全三路一次，再加三个「去掉某一路」的两两组合
    contexts = ((0, 1, 2), *combinations(range(3), 2))
    full = full_support = agreed = None
    for ids in contexts:
        remaining = list(ids)
        excluded = [i for i in range(3) if i not in ids]
        # 保持每个高频采样原样不动。整轨移除会把「归属本来就存疑」
        # 的那份干扰也一起删掉
        audio = mix - low[excluded[0]] if excluded else mix
        raw = witness.separate(audio)
        if raw is None:
            return None
        order = _order(low[remaining], _wave((1 - high) * _spec(raw), n), not excluded)
        if order is None:
            return None
        spectrum = _spec(raw[order])
        support = np.clip(_smooth(np.real(spectrum * np.conj(mix_spec))) / power, 0, 1)
        if not excluded:
            full, full_support, agreed = spectrum, support, support.copy()
        else:
            assert agreed is not None
            agreed[remaining] = np.minimum(agreed[remaining], support)
    assert full is not None and full_support is not None and agreed is not None
    # 若在说话人之间做归一化，会把解释不了的第四种声音硬塞回其中一路。
    # 这里只衰减独立测得的那个图像
    keep = agreed / np.maximum(1e-7, full_support)
    return _wave((1 - high) * base + high * full * keep, n)
