"""检查剩余演唱音频里是不是还藏着现有对白的第二份拷贝喵。这里只看 *剩余* 的演唱部分。"""

from itertools import pairwise

import numpy as np
from scipy.signal import istft, stft

from .sung_evidence import correlation


def corroborated(prior, song, rival, rate):
    """prior 和 rival 能不能在彼此没用过的帧上共同预测出 song；两半都成立才返回真喵。"""
    # 按约 40ms 帧把奇偶帧分成两组，一组拿来拟合、另一组拿来验。
    frames = np.arange(len(prior)) // max(1, round(0.04 * rate)) % 2 == 0
    for m in (frames, ~frames):
        d, s, n = prior[m], song[m], rival[m]
        dv, sv, nv = prior[~m], song[~m], rival[~m]
        gain = np.linalg.lstsq(np.stack([d, n], 1), s, rcond=None)[0]
        only = sv - nv * (n @ s / max(1e-10, n @ n))
        both = sv - gain[0] * dv - gain[1] * nv
        norm = max(1e-9, np.linalg.norm(sv))
        p = max(1e-10, d @ d)
        # 先看 prior、rival 是否彼此独立；再要求两者都有实质贡献，且联合解释度明显优于单独 rival喵。
        if (
            correlation(n - d * (d @ n / p), s - d * (d @ s / p)) <= 0.45
            or gain[0] * np.linalg.norm(dv) / norm <= 0.12
            or gain[1] * np.linalg.norm(nv) / norm <= 0.20
            or 1 - (both @ both) / max(1e-9, only @ only) <= 0.025
        ):
            return False
    return True


def _cos(a, b):
    """返回两个向量的余弦相似度，分母加了 1e-12 保护零向量喵。"""
    return np.vdot(a, b).real / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b))


def _gain(prior, song, wet, target, rival):
    """估计目标音频在 song 里的增益，返回 [0, 1] 区间值；目标更像 rival 或对不上时返回 `None`喵。"""
    # 目标必须明显更像 prior 而不是 rival，同时与 song、wet 都保持正相关。
    if (
        _cos(target, prior) <= max(0.33, _cos(rival, prior) + 0.04)
        or _cos(target, song) < 0.22
        or _cos(target, wet) < 0.04
    ):
        return None
    return np.clip(
        np.vdot(target, song).real / max(1e-12, np.vdot(target, target).real), 0, 1
    )


def conform_to_song(prior, song, wet, target, rival):
    """先从分离结果估计拷贝，再只保留 song 里实际存在的能量，返回同长度的 float32 波形喵。"""

    def spectrum(z):
        """计算短时傅里叶频谱，返回复数频谱矩阵喵。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    def invert(z):
        """把频谱逆变换回时域并裁到 `prior` 的长度喵。"""
        return istft(z, nperseg=512, noverlap=384)[1][: len(prior)].astype("float32")

    spectra = [spectrum(z) for z in (prior, song, wet, target, rival)]
    image = np.zeros_like(spectra[1])
    # 每次取 32 帧、6 个频带组成的时频块，奇数帧与偶数帧交替拟合、交叉验证喵。
    for i in range(0, image.shape[1], 32):
        for lo, hi in pairwise((0, 6, 15, 35, 72, 140, 257)):
            box = (slice(lo, hi), slice(i, i + 32))
            tiles = [z[box] for z in spectra]
            if tiles[0].shape[1] < 6:
                continue
            gains = [_gain(*(z[:, j::2] for z in tiles)) for j in (0, 1)]
            if None in gains or abs(gains[0] - gains[1]) > 0.28:
                continue
            for j, g in enumerate(reversed(gains)):
                image[box][:, j::2] = g * tiles[3][:, j::2]
    # 相位一律取自真正的残差频谱，绝不用 prior 凭空合成新对白喵。
    s = spectra[1]
    mask = np.clip(
        (spectrum(invert(image)) * s.conj()).real / (abs(s) ** 2 + 1e-12), 0, 1
    )
    return invert(s * mask)
