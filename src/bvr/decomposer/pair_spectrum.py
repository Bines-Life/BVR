"""用独立的双人、三人宽带分离结果，限定双轨可以补入的时频成分。"""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

from .context import _DecomposerContext
from .sung_evidence import correlation


def _witness(
    x: np.ndarray, old: np.ndarray, sources: np.ndarray | None, count: int
) -> np.ndarray | None:
    """两条旧轨必须分别找到一个同相的、独占的宽带声源。"""
    if (
        not isinstance(sources, np.ndarray)
        or np.ma.isMaskedArray(sources)
        or sources.dtype.kind != "f"
        or sources.shape != (count, len(x))
        or not np.isfinite(sources).all()
        or np.linalg.norm(x - sources.sum(axis=0)) > 0.1 * np.linalg.norm(x)
    ):
        return None
    scores = np.array([[correlation(a, b) for b in sources] for a in old])
    order = np.argmax(scores, axis=1).tolist()
    if order[0] == order[1]:
        return None
    for i, j in enumerate(order):
        if scores[i, j] < 0.85 or abs(scores[1 - i, j]) > 0.2:
            return None
    if count == 3:
        third = 3 - sum(order)
        if np.linalg.norm(sources[third]) > 0.1 * np.linalg.norm(x):
            return None
        order.append(third)
    return sources[order]


def _supported_delta(
    before: np.ndarray, proposed: np.ndarray, pair: np.ndarray, triple: np.ndarray
) -> np.ndarray:
    """只补同方向的缺音，不直接转录宽带模型的输出。"""

    # 16 kHz 下每帧 32 ms，步进 8 ms，保留相位。尾窗补零后恢复原长度。
    def transform(y):
        return stft(y, nperseg=512, noverlap=384)[-1]

    old = transform(before)
    change = transform(proposed - before)
    wide = transform(triple)
    power = np.abs(change) ** 2

    def support(estimate):
        # 独立模型自己观察到的增量中，沿提议变化方向的分量。
        return np.real(np.conj(change) * (estimate - old)) / np.maximum(power, 1e-15)

    vote = np.minimum(support(transform(pair)), support(wide[:2]))
    # 两个模型都支持一半以上才逐渐放行。不能抵消原有的发声。
    mask = np.clip(2 * vote - 1, 0, 1)
    mask[np.real(np.conj(old) * change) < 0] = 0
    # 局部的第三人也可能很轻。除全轨的 10% 幅度上限之外，每个时频
    # 单元中未认领声源也要低于待补成分的 10%，5% 至 10% 间平滑减弱。
    rival = np.abs(wide[2]) / np.maximum(np.abs(change), 1e-12)
    mask *= np.clip(2 - 20 * rival, 0, 1)
    delta = istft(change * mask, nperseg=512, noverlap=384)[1][:, : before.shape[1]]
    # 重叠相加的帧会跨过静音区边界；只允许在候选确实发声的地方补音。
    delta[proposed == 0] = 0
    return delta


def additions(
    engine: _DecomposerContext, x: np.ndarray, before: np.ndarray, proposed: np.ndarray
) -> np.ndarray | None:
    """仅使用本机已校验的权重。缺少任一独立观测时不作猜测。"""
    if engine._pair_separator is None or engine._wideband is None:
        return None
    pair = _witness(x, before, engine._pair_separator.separate_cached(x), 2)
    if pair is None:
        return None
    triple = _witness(x, before, engine._wideband.separate_cached(x), 3)
    if triple is None:
        return None
    return _supported_delta(before, proposed, pair, triple)
