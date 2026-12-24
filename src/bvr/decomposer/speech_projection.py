"""把剩余对话频谱按能量占比分摊到各路受支持的语音图像上喵。"""

from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft


def project_speech(
    dialogue: np.ndarray, groups: list[np.ndarray], rate: int
) -> list[np.ndarray]:
    """按各组的功率谱占比，把 `dialogue` 与各组之和的差额重新分配回去，返回各组波形。"""
    # 只有一组时差额全是它自己的，直接返回原波形，不用做 STFT。
    if len(groups) == 1:
        return [dialogue]

    def spec(a):
        """返回 STFT 幅度谱，512 点窗、384 点重叠。"""
        return stft(a, nperseg=512, noverlap=384)[2]

    g = np.stack([spec(x) for x in groups])
    p = np.abs(g) ** 2
    # 3700 Hz 以上的高频部分用 2100~3700 Hz 的平均功率代替，避免高频失配把比例带偏。
    cut = round(3700 * 512 / rate)
    p[:, cut:] = p[:, round(2100 * 512 / rate) : cut].mean(axis=1, keepdims=True)
    # 加 1e-16 防止静音 bin 除零；按 p 的归一化占比分摊差值。
    p += 1e-16
    z = g + p / p.sum(axis=0) * (spec(dialogue) - g.sum(axis=0))
    # 逐组逆变换，截到 `dialogue` 长度并统一转成 float32。
    return [
        istft(x, nperseg=512, noverlap=384)[1][: len(dialogue)].astype("float32")
        for x in z
    ]
