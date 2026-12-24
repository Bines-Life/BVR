"""从三张独立引导出来的 image 里恢复全频带的语音和伴奏喵。"""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def _stable_pan(
    mid: np.ndarray, side: np.ndarray, fraction: np.ndarray, top_bin: int
) -> float | None:
    """在某个源占主导的频点上，估计它自己的 side 与 mid 比值喵。

    只用 guide 占比超过 0.80 的频点，忽略 DC 附近最前面两个 bin 和 cutoff 以上。
    返回加权中位数意义下的 pan；证据不足就返回 None，别乱猜。
    """
    x, y = mid[2:top_bin], side[2:top_bin]
    # 占比够高才采信；mid 幅值还得大于该源最大幅值的千分之一。
    use = (fraction[2:top_bin] > 0.80) & (
        np.abs(x) > max(1e-10, 0.001 * float(np.max(np.abs(x))))
    )
    if not np.any(use):
        return None
    v = y[use] / x[use]
    weight = abs(x[use])
    # 只保留虚部很小的样本，杂相位的频点不配参与投票。
    real = abs(v.imag) < 0.08
    # 把 [-1.025, 1.025] 切成 42 个边界做加权直方图，再找峰所在 bin。
    edges = np.linspace(-1.025, 1.025, 42)
    mass, _ = np.histogram(v.real[real], edges, weights=weight[real])
    centers = (edges[:-1] + edges[1:]) / 2
    peak = centers[np.argmax(np.convolve(mass, np.ones(3), "same"))]
    close = abs(v - peak) < 0.10
    # 峰附近至少要 12 个样本、且占总权重 55% 以上，否则认为分布太散喵。
    if close.sum() < 12 or weight[close].sum() < 0.55 * weight.sum():
        return None
    near = v[close].real
    order = np.argsort(near)
    cumulative = weight[close][order].cumsum()
    # 取加权累积到一半的位置，也就是加权中位数。
    return float(near[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def filter_music_images(
    mix: np.ndarray,
    side: np.ndarray | None,
    guides: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    rate: int,
) -> tuple[list[np.ndarray], bool]:
    """按 speech A、speech B、bed 的顺序接收三张 guide，它们的峰值不需要归一化喵。

    返回前两个是两位说话人的全频带 image，最后一个是剩下的 bed；第二个返回值表示
    这次有没有用上 mid/side 空间信息。
    """
    size = 1024
    hop = size // 4

    def spectrum(x):
        """做一次短时傅里叶变换，只返回复数频谱，窗长固定 1024 喵。"""
        return stft(x, fs=rate, nperseg=size, noverlap=size - hop)[2]

    x = spectrum(mix)
    g = np.stack([spectrum(s) for s in guides])
    p = abs(g) ** 2
    # SepFormer 只在 8 kHz 下工作。超出它通带的部分改用全频带音乐估计，
    # 再按两个声音各自在高频段的局部能量来分配 vocal 能量喵。
    lo, hi, cut = [round(hz * size / rate) for hz in (2100, 3600, 3700)]
    upper = p[:2, lo:hi].sum(axis=1)
    share = upper / (upper.sum(axis=0) + 1e-18)
    p[:2, cut:] = share[:, None, :] * abs(spectrum(vocals)[cut:]) ** 2
    # bed 的谱取 guide 和伴奏估计里较大的那个，宁可多归给 bed。
    p[2] = np.maximum(p[2], abs(spectrum(accompaniment)) ** 2)
    # 没人认领的频点默认归 background，绝不能默认归给某个说话人；加个极小量防除零。
    p[2] += 1e-16
    fraction = p / p.sum(axis=0)
    spatial = False
    if side is not None:
        # 有 side 通道时，先给三个源各估一个 pan，再用两通道 Wiener 解重建喵。
        y = spectrum(side)
        pans = [_stable_pan(x, y, f, cut) for f in fraction]
        # 三个源的 pan 都得估出来，而且两两之间至少差 0.18 才值得用空间信息。
        if all(pan is not None for pan in pans):
            q = np.asarray(pans, dtype=np.float64)[:, None, None]
            if np.min(np.diff(np.sort(q[:, 0, 0]))) >= 0.18:
                # 每张 image 在 mid/side 下的 steering vector 是 (1, pan)。
                # 两通道 Wiener 解把观测到的 side 当作第二个约束，正则项 1e-4
                # 负责压住接近奇异的频点，别让它除炸喵。
                mean = (q * fraction).sum(axis=0)
                variance = (fraction * (q - mean) ** 2).sum(axis=0)
                images = fraction * (
                    x + (q - mean) * (y - mean * x) / (variance + 1e-4)
                )
                spatial = True
    if not spatial:
        # 没有空间解时保留分离器自己估的相位，只把总和里缺的那部分按 fraction
        # 分摊下去，4 kHz 以上的频段就是这样补回来的喵。
        images = g + fraction * (x - g.sum(axis=0))
    # ISTFT 回时域，截到和 mix 一样长；bed 直接用 mix 减去两张语音 image 得到。
    result = [
        istft(z, fs=rate, nperseg=size, noverlap=size - hop)[1][: len(mix)].astype(
            np.float32
        )
        for z in images[:2]
    ]
    result.append(mix - result[0] - result[1])
    return result, spatial
