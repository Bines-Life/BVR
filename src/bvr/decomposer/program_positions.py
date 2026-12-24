"""利用源电平的变化，估计平稳的对白与节目音频在 stereo 里的位置喵。"""

from __future__ import annotations

import numpy as np
from scipy.signal import stft


def _position_estimate(x: np.ndarray, size: int) -> np.ndarray | None:
    """从双声道窗口的协方差变化里解出两个固定源的位置，解不出来返回 None 喵。

    x 的形状是 2 行；先白化，再看各帧两通道功率差与互项的二维对比度是否只沿一个方向变化。
    """
    stop = x.shape[1] // size * size
    # 窗口不到 8 个，协方差统计太不稳，直接放弃。
    if stop < 8 * size:
        return None
    frames = x[:, :stop]
    values, basis = np.linalg.eigh(frames @ frames.T / stop)
    # 最小特征值太小说明两通道几乎共线，白化会放大噪声，不做喵。
    if values[0] < max(1e-12, 0.01 * values[1]):
        return None
    color = basis * np.sqrt(values)
    white = np.linalg.solve(color, frames).reshape(2, -1, size)
    # p 是每帧每通道的功率，cross 是两通道互项的 2 倍，合起来就是对比度向量。
    p = np.mean(white**2, axis=2)
    cross = 2 * np.mean(white[0] * white[1], axis=1)
    contrast = np.stack([p[0] - p[1], cross])
    power, axes = np.linalg.eigh(contrast @ contrast.T)
    # 两个互不相关、位置固定的源，这些协方差变化应该共用同一个轴；出现第三个源
    # 或者有剪辑，一般就会破坏这种一致性喵。
    if power[-1] < 1e-8 or power[0] > 0.14 * power[-1]:
        return None
    angle = 0.5 * np.arctan2(axes[1, -1], axes[0, -1])
    u, v = np.cos(angle), np.sin(angle)
    columns = color @ np.array([[u, -v], [v, u]])
    # 第一列投影接近零就除不了，说明位置解退化。
    if np.min(np.abs(columns[0])) < 1e-8:
        return None
    # 第二列除第一列得到两个源的位置，排序后要求分开超过 0.40、绝对值都小于 1.06 喵。
    pos = np.sort(columns[1] / columns[0])
    return pos if pos[1] - pos[0] > 0.40 and np.max(np.abs(pos)) < 1.06 else None


def program_positions(
    mid: np.ndarray, side: np.ndarray, rate: int
) -> tuple[float, float] | None:
    """估计节目里两个固定源在 mid/side 上的位置，返回排序后的二元组或 None 喵。

    先把录音切成约 3 秒一段的窗口，每段分别估位置或认作单源；中位数结果要彼此
    足够一致，再用只被单个源占据的频点做一次细化，最后交给 `consistent_positions` 复核。
    """
    # 太短或者 mid/side 长度不一致都没法估。
    if len(mid) < 2.5 * rate or len(mid) != len(side):
        return None
    # 用有限长度窗口来估，变化才会被看到而不是被平均掉；单源窗口只有在能拟合
    # 已知位置时才允许保留喵。
    x = np.stack((mid, side)).astype(float)
    size = max(1, round(0.06 * rate))
    spans = np.array_split(x, max(2, int(np.ceil(len(mid) / (3.0 * rate)))), axis=1)
    positions = []
    solo = []
    for part in spans:
        z = _position_estimate(part, size)
        if z is not None:
            positions.append(z)
            continue
        # 单源窗口：用 side ≈ p * mid 拟合，残差范数要小于能量平方根的 8% 才采信喵。
        energy = part[0] @ part[0]
        if energy < 1e-9:
            continue
        p = part[1] @ part[0] / energy
        if np.linalg.norm(part[1] - p * part[0]) > 0.08 * np.sqrt(energy):
            return None
        solo.append(p)
    if not positions:
        return None
    pos = np.median(positions, axis=0)
    # 任一窗口偏离中位数超过 0.10，或者单源窗口对不上任何一个位置，都判不一致。
    if np.any(np.abs(np.stack(positions) - pos) > 0.10) or any(
        np.min(abs(pos - p)) > 0.10 for p in solo
    ):
        return None
    # 用只被单个源主导的频点来修正有限窗口带来的小偏差喵。
    # 长节目上限制一下工作量，同时别用不连续的 FFT 窗口。
    probe = np.concatenate(
        [
            part[:, : min(size * 10, part.shape[1])]
            for part in spans[:: max(1, len(spans) // 24)]
        ],
        axis=1,
    )
    spec = stft(probe, nperseg=512, noverlap=384, axis=-1)[2][:, 3:130]
    m, y = spec
    weight = np.abs(m)
    # 忽略 mid 幅值小于最大值 0.2% 的频点，它们基本是噪声。
    mask = weight > max(1e-9, 0.002 * float(np.max(weight)))
    if not np.any(mask):
        return None
    ratio = y[mask] / m[mask]
    weight = weight[mask]
    for j, p in enumerate(pos):
        near = np.abs(ratio - p) < 0.09
        # 落在位置附近 0.09 以内的频点，权重要占到 5% 以上才拿来细化喵。
        if np.sum(weight[near]) < 0.05 * np.sum(weight):
            return None
        val = ratio.real[near]
        ix = np.argsort(val)
        mass = np.cumsum(weight[near][ix])
        # 取加权中位数作为细化后的位置。
        pos[j] = val[ix[np.searchsorted(mass, 0.5 * mass[-1])]]
    pair = float(pos[0]), float(pos[1])
    return pair if consistent_positions(spans, pair, rate) else None


def consistent_positions(
    spans: list[np.ndarray], pos: tuple[float, float], rate: int
) -> bool:
    """复核每个窗口的每个 0.65 秒小段里，都没有第三个稳定的比值方向喵。

    如果某个小段里出现大量既不像 pos[0] 也不像 pos[1]、虚部很小的频点，并且集中在
    同一个比值 bin 上，就说明有第三个声源或者剪辑，返回 False。
    """
    # 平均协方差会掩盖两段响亮音频之间的剪辑，所以逐段检查；哪怕第三方向只在
    # 一小段里出现，也要把它揪出来喵。
    for part in spans:
        m, y = stft(part, nperseg=512, noverlap=384, axis=-1)[2][:, 3:130]
        for ms, ys in zip(
            np.array_split(m, max(1, round(part.shape[1] / (0.65 * rate))), axis=1),
            np.array_split(y, max(1, round(part.shape[1] / (0.65 * rate))), axis=1),
            strict=True,
        ):
            mass = np.abs(ms)
            # 只统计 mid 幅值超过该小段最大值 0.6% 的频点。
            use = mass > max(1e-9, 0.006 * float(np.max(mass)))
            if not np.any(use):
                continue
            ratios = ys[use] / ms[use]
            weights = mass[use]
            # 离两个已知位置都超过 0.12、虚部又小于 0.035 的频点，算是「第三个方向」的候选喵。
            off = (np.minimum(abs(ratios - pos[0]), abs(ratios - pos[1])) > 0.12) & (
                abs(ratios.imag) < 0.035
            )
            hist, _ = np.histogram(
                ratios.real[off], np.linspace(-1.1, 1.1, 45), weights=weights[off]
            )
            # 某一个 bin 就占了全部权重的 11% 以上，说明存在稳定的第三个方向，不通过喵。
            if np.max(hist) > 0.11 * np.sum(weights):
                return False
    return True
