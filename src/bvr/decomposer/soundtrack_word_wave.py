"""用 stem 和原始 mix 的局部分离结果，估计歌唱 stem 里夹着的短词喵。"""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .sung_evidence import correlation


def local_word(engine, voice, mixture, guide, competitor, core):
    """对 `voice`/`mixture` 各跑 2 路与 3 路分离，挑出最像 `guide` 的声道并返回 (原始波形, 置信加权波形)。"""
    choices = []
    # 两个来源乘两种分离模型，共 4 组候选；每组记录目标声道、与 guide 的相关、与对手的分差、其余声道与对手的相关。
    for source in (voice, mixture):
        for count, model in ((2, engine._pair_separator), (3, engine._wideband)):
            outputs = model.separate(source)
            if outputs is None or len(outputs) != count:
                return None
            ranks = [correlation(y[core], guide[core]) for y in outputs]
            i = int(np.argmax(ranks))
            target = outputs[i]
            rest = sum(
                (y for k, y in enumerate(outputs) if k != i),
                start=np.zeros_like(source),
            )
            choices.append(
                (
                    target,
                    ranks[i],
                    ranks[i] - correlation(target[core], competitor[core]),
                    correlation(rest[core], competitor[core]),
                )
            )
    # 前两组来自 `voice`：必须明显贴近 guide、甩开对手，且剩余声道确实归对手。
    if any(
        m < 0.65 or margin < 0.18 or rival < 0.65 for _, m, margin, rival in choices[:2]
    ):
        return None
    # 后两组来自 `mixture`：噪声更大，放宽到 >= 0.40 相关，但仍要保持 0.10 的领先。
    if min(c[1] for c in choices[2:]) < 0.40 or max(c[2] for c in choices[2:]) < 0.10:
        return None

    def spectrum(z):
        """返回 STFT 幅度谱，512 点窗、384 点重叠。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    def invert(z):
        """把频谱逆变换回与 `voice` 等长的 float32 波形。"""
        return istft(z, nperseg=512, noverlap=384)[1][: len(voice)].astype("float32")

    smooth = lambda z: uniform_filter(z, size=(3, 5), mode="nearest")
    power = lambda z: np.maximum(1e-12, smooth(abs(z) ** 2))

    def coherence(a, b):
        """平滑后的局部相干系数，范围为 [0, 1]。"""
        return smooth((a * b.conj()).real) / np.sqrt(power(a) * power(b))

    def share(a, mix):
        """`a` 在混合能量中的占比，用作频 bin 的归属概率。"""
        return power(a) / (power(a) + power(mix - a))

    d, t, x, w = [spectrum(c[0]) for c in choices]
    song, wide = spectrum(voice), spectrum(guide)
    # 目标声道要和两路分离结果都相干，至少在其中一路里明显高于歌手成分。
    agree = np.clip((coherence(d, t) - 0.30) / 0.55, 0, 1) * np.clip(
        (np.maximum(coherence(d, x), coherence(d, w)) - 0.18) / 0.55, 0, 1
    )
    # 压低那些被整首 song 或局部分离判定为歌手的频 bin。
    confidence = (
        share(d, song) * np.maximum(share(t, song), share(wide, song))
    ) ** 0.25
    # 返回两份：未经置信加权的词，以及按 singer 占比开四次方压低后的词。
    return invert(d * agree)[core], invert(d * agree * confidence)[core]
