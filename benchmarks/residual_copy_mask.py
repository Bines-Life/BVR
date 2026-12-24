"""在 16 kHz 信号上试做的拷贝估计实验喵，BVR 运行时不走这里，哼。"""

import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.signal import istft, stft

from bvr.audio import normalize_level
from bvr.decomposer.sung_evidence import correlation


def spectrum(x):
    """做 512 点 STFT（跳 128 点），返回复频谱喵。"""
    return stft(x, nperseg=512, noverlap=384)[2]


def inverse(z, n):
    """把频谱做逆 STFT 并截回 n 个采样点，统一成 float32 喵。"""
    return istft(z, nperseg=512, noverlap=384)[1][:n].astype(np.float32)


def smooth(z):
    """对频谱做 (3, 7) 的均匀平滑，降低单帧抖动喵。"""
    return uniform_filter(z, (3, 7), mode="nearest")


def power(z):
    """平滑后的功率谱，下限 1e-13 防止后续除零喵。"""
    return np.maximum(1e-13, smooth(abs(z) ** 2))


def coherence(a, b):
    """计算两个复频谱的局部相干度，范围大致在 0~1 喵。"""
    return smooth((a * b.conj()).real) / np.sqrt(power(a) * power(b))


def ramp(x, low, high):
    """线性斜坡窗：x 低于 low 为 0，高于 high 为 1，中间线性过渡喵。"""
    return np.clip((x - low) / (high - low), 0, 1)


def held_out_coherence(d, b):
    """按块留出训练数据的相干度估计，保证被评分的块不出现在训练帧里喵。"""
    # 一帧跨 4 个 hop；被评分的块里任何采样点都不能出现在训练帧中，首尾块也一样喵。
    time = np.arange(d.shape[1])
    out = np.zeros_like(d.real)
    for left in range(0, len(time), 8):
        right = min(left + 8, len(time))
        # 训练帧必须和 [left, right) 这个评分块在当前帧及邻近 ±… 上都不重叠喵。
        fit = (time <= left - 4) | (time >= right + 3)
        fit &= (
            (abs(time - (left + right - 1) / 2) <= 27)
            & (time >= 2)
            & (time < len(time) - 2)
        )
        if fit.sum() < 4:
            continue
        a, x = d[:, fit], b[:, fit]
        avg = lambda z: uniform_filter1d(z.mean(axis=1), 5, mode="nearest")
        out[:, left:right] = (
            avg((a * x.conj()).real)
            / np.sqrt(np.maximum(1e-24, avg(abs(a) ** 2) * avg(abs(x) ** 2)))
        )[:, None]
    return out


def copy_estimate(owner, background):
    """估计背景里有多少是说话人轨的拷贝；条件不满足或相关性太弱就返回 None 喵。"""
    if (
        len(owner) < 2048
        or np.linalg.norm(background) < np.linalg.norm(owner)
        or correlation(owner, background) < 0.25
    ):
        return None
    d, b = map(spectrum, (owner, background))
    weight = abs(d) ** 2
    local, held = coherence(d, b), held_out_coherence(d, b)
    # 高相干能量要占足够比例，否则证据不足直接放弃喵。
    if min(weight[local > 0.5].sum(), weight[held > 0.4].sum()) < 0.5 * weight.sum():
        return None
    gain = np.clip(1.25 * smooth((d * b.conj()).real) / power(b), 0, 1)
    # 局部和留出两个相干度都要过各自斜坡窗，再用 gain 加权投影回时域喵。
    gain *= ramp(local, 0.30, 0.82) * ramp(held, 0.20, 0.65)
    gain[:4] = 0
    gain[161:] = 0
    z = inverse(b * gain, len(owner))
    z[owner == 0] = 0
    return z if correlation(z, owner) >= 0.35 else None


def verify_copy(engine, owner, bg, estimate, lanes, other_anchor):
    """用两路 lanes 的相干度和声纹锚点复核拷贝估计，通过才返回要搬移的波形喵。"""
    b, d, z = map(spectrum, (bg, owner, estimate))
    u, v = map(spectrum, lanes)
    # 两路 lanes 既要彼此相干，又要都和说话人轨相干，权重才给得出来喵。
    weight = ramp(coherence(u, v), 0.55, 0.91) * ramp(
        np.minimum(coherence(u, d), coherence(v, d)), 0.50, 0.87
    )
    project = lambda h: np.clip(smooth((h * b.conj()).real) / power(b), 0, 1)
    y = inverse(b * weight * project(z), len(bg))
    y[owner == 0] = 0
    if np.linalg.norm(y) < 0.085 * np.linalg.norm(owner):
        return None
    # 声纹复核：候选 y 要靠近 anchor，且不能比 owner 本身还差太多喵。
    vec = lambda q: engine._embedder.embed(normalize_level(q), engine.sample_rate)
    anchor = vec(other_anchor)
    sim = vec(y) @ anchor
    if sim < 0.20 or sim < vec(owner) @ anchor - 0.12:
        return None
    # 最终搬移量取投影增益和 0.45 倍“说话人/背景能量比”的较小者，防止放大喵。
    gain = np.minimum(project(spectrum(y)), 0.45 * np.sqrt(power(d) / power(b)))
    moved = inverse(b * gain, len(bg))
    moved[owner == 0] = 0
    return moved
