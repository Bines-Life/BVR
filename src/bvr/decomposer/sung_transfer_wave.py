"""量测说话人总线上本来就已经存在的演唱成分喵。

用两端的提示片段去问模型哪个输出是谁，再用频谱掩码把唱的部分剥出来。
"""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..audio import normalize_level
from .boundary_identity import _flanks
from .sung_evidence import correlation, scores


def split_with_roles(engine, signal, reader, singer, model, alternate):
    """在左右两段互不相交的 flank 上辨认两个声源，返回 `(朗读成分, 演唱成分)` 或 `None` 喵。

    两段提示都不进入被打分的中间区域；`alternate` 为真时换一套更宽的窗口与权重。
    """
    # flank 宽度约 1.15 s（alternate 时 1.37 s），中间的干净信号才是真正测量对象。
    w = round((1.37 if alternate else 1.15) * engine.sample_rate)
    a = _flanks(reader, w, len(signal), 0.41 if alternate else 0.17)
    b = _flanks(singer, w, len(signal), 0.70 if alternate else 0.50) * (
        1.12 if alternate else 0.85
    )
    mid = normalize_level(signal)
    source = a + b
    # 中间整段替换成归一化后的原始信号，提示只留在两端。
    source[w:-w] = mid
    outputs = model.separate(source)
    # alternate 模式下模型应给出 3 路输出，否则 2 路；路数不对直接判失败。
    if outputs is None or len(outputs) != (3 if alternate else 2):
        return None
    # 对每路输出，分别量它在左、右两个 flank 上与提示 a、b 的相关度。
    ranks = np.array(
        [
            [
                [correlation(y[sl], z[sl]) for z in (a, b)]
                for sl in (slice(0, w), slice(-w, None))
            ]
            for y in outputs
        ]
    )
    ids = ranks.mean(1).argmax(0)
    # 两路 flank 必须指向不同的输出；且每个被选中的输出在两个 flank 上都要
    # 稳定压倒对手（相关 >= 0.55，领先 >= 0.15）。
    if ids[0] == ids[1] or any(
        ranks[i, :, k].min() < 0.55
        or (ranks[i, :, k] - ranks[i, :, 1 - k]).min() < 0.15
        for k, i in enumerate(ids)
    ):
        return None
    # 中间区域用的是归一化信号，这里按原信号与归一化信号的能量比还原幅度。
    gain = np.linalg.norm(signal) / max(1e-10, np.linalg.norm(mid))
    return tuple(outputs[i, w:-w] * gain for i in ids)


def shared_singer(prior, roles):
    """从先验演唱波形和若干 `(朗读, 演唱)` 估计里取交集，合成一条共享的演唱波形喵。

    频谱掩码对每路都取最小值，再乘到先验的 STFT 上，保证只会削弱不会凭空加料。
    """
    def spectrum(z):
        """求 STFT 幅度谱（512 点窗、384 点重叠），只取幅度部分喵。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    def smooth(z):
        """对频谱做 3×5 的均匀平滑，压一压单个时频点的抖动喵。"""
        return uniform_filter(z, size=(3, 5), mode="nearest")

    h = spectrum(prior)
    power = np.maximum(1e-14, smooth(abs(h) ** 2))
    masks = []
    for voice, singer in roles:
        u, v = spectrum(voice), spectrum(singer)
        spoken, sung = [np.maximum(1e-14, smooth(abs(q) ** 2)) for q in (u, v)]
        # 先验与演唱成分的平滑互谱，除以先验功率得到 soft mask，
        # 再乘以「演唱 / 朗读+演唱」的能量占比，最后夹到 [0, 1]。
        phase = np.clip(smooth((v * h.conj()).real) / power, 0, 1)
        masks.append(phase * sung / (spoken + sung))
    # 所有路掩码取逐点最小值，ISTFT 回时域后截回先验长度。
    return istft(h * np.min(masks, axis=0), nperseg=512, noverlap=384)[1][
        : len(prior)
    ].astype("float32")


def sung_parts(engine, part):
    """歌手可能唱着唱着插一句说话：这里同时校验身份和局部的发声方式喵。

    返回只保留演唱片段的波形，片段边缘用 1.6 s 的汉宁窗平滑过渡。
    """
    r = engine.sample_rate
    n = len(part)
    # 窗口 1.6 s、步长 1/3 窗宽，覆盖尽量多的局部位置。
    width = min(n, round(1.6 * r))
    step = width // 3
    spots = sorted({*range(0, n - width + 1, step), n - width})
    shape = np.hanning(width).astype("float32")
    mask = np.zeros(n, "float32")
    for k in spots:
        q = part[k : k + width]
        # 比整段能量低 10% 以上的窗口太轻，不参与判定。
        if np.linalg.norm(q) < 0.10 * np.linalg.norm(part):
            continue
        t = scores(engine, q)
        # 窗口内 singing >= 0.25 且比 speech 高 0.10，才把这段标成演唱。
        if t["singing"] >= max(0.25, t["speech"] + 0.10):
            mask[k : k + width] = np.maximum(mask[k : k + width], shape)
    return part * mask
