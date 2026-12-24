"""在不挪动竞争声部的前提下，拟合出已核实对白在剩余音频里的又一份拷贝喵。"""

from itertools import pairwise

import numpy as np
from scipy.signal import istft, stft


def _remove_rival(z: np.ndarray, rival: np.ndarray) -> np.ndarray | None:
    """在奇偶半帧上分别回归掉 `rival` 的成分，返回去竞争后的频谱；帧数不足或残差太小时返回 `None`喵。"""
    halves = [(z[:, k::2], rival[:, k::2]) for k in (0, 1)]
    if min(a.shape[1] for a, _ in halves) < 3:
        return None
    # 奇偶两半分别求 rival 对目标的最小二乘系数，两半系数应当一致才可信。
    coeffs = [
        np.vdot(b, a) / max(1.0e-10, float(np.vdot(b, b).real)) for a, b in halves
    ]
    clean = z.copy()
    if abs(coeffs[0] - coeffs[1]) < 0.35 and max(abs(q) for q in coeffs) <= 2:
        # reversed 是为了让 parity=0 与 coeffs[0] 对齐，别被顺序绕晕了喵。
        for k, h in enumerate(reversed(coeffs)):
            clean[:, k::2] -= h * rival[:, k::2]
    return clean if np.linalg.norm(clean) >= 0.15 * np.linalg.norm(z) else None


def supported_copy(
    candidate: np.ndarray,
    song: np.ndarray,
    mix_residual: np.ndarray,
    spoken: np.ndarray,
    rival: np.ndarray,
) -> np.ndarray:
    """在交替的 STFT 帧上估计增益，再把每份拟合只应用到它没参与估计的那一半帧上喵。"""
    spec = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    lane, *views = map(spec, (candidate, song, mix_residual, spoken, rival))
    change = np.zeros_like(lane)
    # 频带边界大致按临界带分布切，低频细、高频粗。
    bands = (1, 5, 10, 17, 27, 43, 68, 100, 144, 200, 257)
    for start in range(0, lane.shape[1], 20):
        for low, high in pairwise(bands):
            region = slice(low, high), slice(start, start + 20)
            z = _remove_rival(lane[region], views[-1][region])
            if z is None:
                continue
            gains = []
            # 奇偶两半互相留出，各自只在自己的训练半上拟合增益。
            for parity in (0, 1):
                ref = z[:, parity::2]
                power = float(np.vdot(ref, ref).real)
                if power < 1.0e-9:
                    break
                other = [a[region][:, parity::2] for a in views]
                dots = np.array([np.vdot(ref, a) for a in other])
                coherence = dots / np.maximum(
                    1.0e-10,
                    np.sqrt(power) * np.array([np.linalg.norm(a) for a in other]),
                )
                in_song, in_mix, in_voice, in_rival = coherence
                # 拷贝必须在 song 和原始混合残差里都同相，光有相同音高并不能确定归属喵。
                if (
                    in_song.real < 0.60
                    or in_mix.real < 0.16
                    or abs(in_voice) < 0.35
                    or abs(in_rival) >= abs(in_voice)
                ):
                    break
                gains.append(min(1.0, float(dots[:2].real.min() / power)))
            # 两半增益差小于 0.30 才采用，然后把这一半的增益用回另一半上喵。
            if len(gains) == 2 and abs(gains[0] - gains[1]) < 0.30:
                for parity, gain in enumerate(reversed(gains)):
                    change[region][:, parity::2] = gain * z[:, parity::2]
    moved = istft(change, nperseg=512, noverlap=384)[1][: len(spoken)].astype("float32")
    # 只在原对白已经占据的采样上输出，其余位置保持静音。
    moved[spoken == 0] = 0
    return moved
