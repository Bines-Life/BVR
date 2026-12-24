"""把候选的影视配乐人声归到真正承载它的那些总线上喵。"""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .sung_evidence import correlation, scores


def projected_part(bus, singer, alternate, dialogue):
    """按时频掩码从 `bus` 中投影出人声部分，返回与 `bus` 等长的 float32 波形喵。"""

    def spec(x):
        """做 512 点 STFT（重叠 384 点）并返回复数频谱喵。"""
        return stft(x, nperseg=512, noverlap=384)[2]

    def smooth(x):
        """用 5×9 邻域做最近边界模式的均匀平滑喵。"""
        return uniform_filter(x, (5, 9), mode="nearest")

    def power(x):
        """计算平滑后的功率谱，并用 1e-14 兜底避免除零喵。"""
        return np.maximum(1e-14, smooth(abs(x) ** 2))

    def cross(x, y):
        """计算两谱平滑后的实部互谱喵。"""
        return smooth((x * y.conj()).real)

    s, v, d, b = map(spec, (singer, alternate, dialogue, bus))
    # gain 由 bus 与主唱的互谱决定，agreement 衡量两个处理顺序的一致性，
    # protection 在对话能量强的地方压低掩码
    gain = np.clip(cross(b, s) / power(s), 0, 1)
    agreement = np.clip(cross(s, v) / np.sqrt(power(s) * power(v)), 0, 1)
    protection = power(s) / (power(s) + 0.2 * power(d))
    return istft(s * gain * np.sqrt(agreement * protection), nperseg=512, noverlap=384)[
        1
    ][: len(bus)].astype(np.float32)


def sings(engine, x):
    """判断这段音频更像唱歌而非说话，返回布尔值喵。"""
    # 能量太低直接当作不是唱歌
    if np.mean(x * x) < 1e-10:
        return False
    p = scores(engine, x)
    # singing 概率要 >=0.35，且至少比 speech 高 0.12
    return p["singing"] >= max(0.35, p["speech"] + 0.12)


def checked_part(bus, singer, alternate, dialogue):
    """投影并从 `bus` 切出人声片段；任何一致性校验不过就返回 None 喵。"""
    if correlation(bus, singer) < 0.12:
        return None
    move = projected_part(bus, singer, alternate, dialogue)
    if (
        min(correlation(move, singer), correlation(move, alternate)) < 0.45
        or abs(correlation(move, dialogue)) > 0.14
    ):
        return None
    # 前后两半里，move 都必须解释得了 bus 的真实能量。在音乐上估计的掩码
    # 不能把歌手凭空塞到静音或无关的说话人轨上
    for b, y in zip(np.array_split(bus, 2), np.array_split(move, 2), strict=True):
        if 2 * (b @ y) <= y @ y or np.linalg.norm(y) < 0.035 * np.linalg.norm(b):
            return None
    return move
