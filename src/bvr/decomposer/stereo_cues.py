"""从语音频段时频点估计两个稳定的立体声声像位置喵。

用 mid/side 比值做直方图找两个峰，给后面的立体声反解提供 pan 系数。
"""

import numpy as np

from ..audio import MasterAudio


def stereo_pan_pair(master: MasterAudio) -> tuple[float, float] | None:
    """在语音频段的时频点里找出两个反复出现的 mid/side 比值喵。

    返回 `(pan_a, pan_b)`；不是双声道、样本太少或证据不够两个独立声像时返回 `None`。
    """
    # 单声道直接没戏，立体声反解至少得有两个通道才行。
    if master.channels != 2:
        return None
    # 帧长约 32 ms（且不少于 16 个采样），最多取 384 帧做统计，避免长音频拖慢速度。
    size = max(16, round(0.032 * master.sample_rate))
    count = min(384, master.frame_count // size)
    if count < 12:
        return None
    starts = np.linspace(0, master.frame_count - size, count, dtype=int)
    frames = master.samples[starts[:, None] + np.arange(size)]
    bins = np.fft.rfftfreq(size, 1 / master.sample_rate)
    spectrum = np.fft.rfft(frames * np.hanning(size)[None, :, None], axis=1)
    # 只看 100～4000 Hz，太高太低都容易被乐器和噪声带偏。
    spectrum = spectrum[:, (bins >= 100) & (bins <= 4000), :]
    if not spectrum.shape[1]:
        return None
    mid = spectrum.mean(axis=2)
    side = (spectrum[:, :, 0] - spectrum[:, :, 1]) * 0.5
    power = abs(mid) ** 2
    # 零星的弱时频点只是噪声，要求既在全局部峰值千分之一以上，也在本帧峰值的 0.2% 以上。
    use = (power > power.max() * 1e-4) & (power > power.max(axis=1)[:, None] * 0.002)
    if not np.any(use):
        return None
    ratios = side[use] / mid[use]
    weights = abs(mid[use])
    # 延迟和混响会让比值带上虚部：它们照样占权重分母，但不给瞬时 pan 投票。
    real = abs(ratios.imag) < 0.07
    # 直方图覆盖 -1.025～1.025，共 41 个 bin，比真实 pan 的取值范围略放宽一点。
    edges = np.linspace(-1.025, 1.025, 42)
    centers = (edges[:-1] + edges[1:]) / 2
    hist, _ = np.histogram(ratios.real[real], edges, weights=weights[real])
    pans: list[float] = []
    for _ in range(2):
        # 先做 3 格滑动平均压掉毛刺，再取峰；第二轮的峰会被清空，避免两次抓到同一个位置。
        peak = centers[np.argmax(np.convolve(hist, np.ones(3), mode="same"))]
        close = abs(ratios - peak) < 0.10
        # 峰的权重不到总量 12% 就说明声像分布太散，不值得反解。
        if weights[close].sum() < 0.12 * weights.sum():
            return None
        # 用加权中位数细化 pan，比直接用 bin 中心更稳。
        order = np.argsort(ratios.real[close])
        mass = weights[close][order].cumsum()
        pan = float(ratios.real[close][order][np.searchsorted(mass, mass[-1] / 2)])
        pans.append(pan)
        hist[abs(centers - pan) < 0.25] = 0
    # 两个 pan 太近时反解会放大噪声；弥散的立体声底噪或第三个强声像也不支持两源模型。
    supported = np.minimum(abs(ratios - pans[0]), abs(ratios - pans[1])) < 0.11
    if abs(pans[0] - pans[1]) < 0.40 or weights[supported].sum() < 0.62 * weights.sum():
        return None
    # 两个清晰说话人可以和更轻的第三声像（比如居中的音乐）共存，
    # 只反解两个位置会把音乐注入语音，所以第三声像太强也直接放弃。
    other = ~supported & (abs(ratios.imag) < 0.035)
    extra, _ = np.histogram(ratios.real[other], edges, weights=weights[other])
    if extra.max() > 0.05 * weights.sum():
        return None
    return pans[0], pans[1]
