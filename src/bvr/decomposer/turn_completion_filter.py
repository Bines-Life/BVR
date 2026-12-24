"""只保留那些有文件内互不相交的说话人线索作支撑的候选片段喵。

先查纯净干声里是否真的吻合，再用参考提示做增益估计，乱凑出来的片段会被扔掉。
"""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .music_first_activity import _fit_music_stems
from .soundtrack_word_identity import _reference
from .sung_evidence import correlation


def compatible_vocal_image(engine, block, offset, part):
    """检查这段候选是否真能由该区块分离出的干声解释，返回布尔值喵。

    会看整段、两个半段和跨边界的中间段，任何一段对不上就判 `False`。
    """
    stems = _fit_music_stems(block, *engine._music.separate(block, engine.sample_rate))
    if stems is None:
        return False
    dry = stems[0][offset : offset + len(part)]
    n = len(part)
    # 整段打分会掩盖「唱到一半才加入的第二个声音」，所以两半和跨边界区域都要单独查。
    windows = [(0, n), (0, n // 2), (n // 4, 3 * n // 4), (n // 2, n)]
    for lo, hi in windows:
        z, q = dry[lo:hi], part[lo:hi]
        # 拟合一个 clamped 到 [0, 2] 的增益，吸收电平差但不容忍结构性差异。
        gain = np.clip((z @ q) / max(1e-12, q @ q), 0, 2)
        if (
            np.linalg.norm(z - gain * q) > 0.2 * np.linalg.norm(q)
            and correlation(z, q) <= 0.83
        ):
            return False
    return True


def _image(engine, query, prompt, foil, offset):
    """用参考提示从带干扰的混合里提取 `query` 的镜像估计，返回波形或 `None` 喵。

    同一段 query 会以周期重复出现，多次取中位数以抵抗提取器的不稳定。
    """
    r = engine.sample_rate
    rep = _reference(query, r)
    # 把干扰者 `foil` 滚动 `offset` 采样、乘 0.7 电平，正负号各跑一次抵消偏置。
    competitor = np.roll(_reference(foil, r), offset) * 0.7
    outputs = [
        engine._extractor.extract(rep + sign * competitor, reference=prompt)
        for sign in (-1, 1)
    ]
    period = len(query) + round(0.064 * r)
    # 把 query 放在连续对手的不同位置上反复试探：提取器可能需要几百毫秒才稳定，
    # 也可能一时跟着对手跑，单次任意位置的结果算不上灵敏度标定。
    repeats = range(period, len(rep) - len(query) + 1, period)
    aligned = []
    for start in repeats:
        a, b = (z[start : start + len(query)] for z in outputs)
        # 正负号两次的结果相关 >= 0.45 才认为这次对齐成功。
        if correlation(a, b) >= 0.45:
            aligned.append((a + b) * 0.5)
    # 对齐成功的次数不到一半+1（且至少 2 次）就放弃，样本太少不可信。
    if len(aligned) < max(2, len(repeats) // 2 + 1):
        return None
    # 参考音频不会进入导出：这些估计只用来给原始候选定增益。
    # 未加扰动的 query 极性恒定，所以可以直接取中位数。
    return np.median(aligned, axis=0) * (
        np.linalg.norm(query) / max(1e-10, np.linalg.norm(rep[: len(query)]))
    )


def owned_wave(engine, part, anchors, foils):
    """用两组锚点各自的参考提示估计 `part` 里属于该说话人的波形，失败返回 `None` 喵。

    两个方向互相交叉校验，只有灵敏度和相关都达标的掩码才会被取最小值合成。
    """
    # 频谱辅助：STFT 幅度谱与 3×5 平滑，后续掩码都建立在平滑功率上。
    spec = lambda x: stft(x, nperseg=512, noverlap=384)[2]
    smooth = lambda x: uniform_filter(x, (3, 5), mode="nearest")
    h = spec(part)
    power = np.maximum(1e-14, smooth(abs(h) ** 2))
    masks = []
    # 两轮交叉：第一轮拿 anchors[0] 作提示、anchors[-1] 作留出校验，第二轮对调。
    for i, (cue, holdout) in enumerate(
        [(anchors[0], anchors[-1]), (anchors[-1], anchors[0])]
    ):
        r = engine.sample_rate
        prompt = _reference(cue, r)
        foil = foils[i % len(foils)]
        offset = round((0.18 + 0.22 * i) * r)
        calibration = _image(engine, holdout, prompt, foil, offset)
        estimate = _image(engine, part, prompt, foil, offset)
        if calibration is None or estimate is None:
            return None
        # 用留出片段量提取灵敏度：拟合系数太小（< 0.10）或相关太低（< 0.48）都不可信。
        sensitivity = float(calibration @ holdout) / max(
            1e-12, float(holdout @ holdout)
        )
        if sensitivity < 0.10 or correlation(calibration, holdout) < 0.48:
            return None
        # 灵敏度的倒数夹在 [0.65, 1.75] 之间作为补偿增益，避免过度放大。
        gain = np.clip(1 / sensitivity, 0.65, 1.75)
        masks.append(
            np.clip(gain * smooth((spec(estimate) * h.conj()).real) / power, 0, 1)
        )
    move = istft(h * np.minimum(*masks), nperseg=512, noverlap=384)[1][
        : len(part)
    ].astype("float32")
    # 挪出来的能量不到原片段 16% 就当作没这条轨，返回 None。
    return move if np.linalg.norm(move) > 0.16 * np.linalg.norm(part) else None
