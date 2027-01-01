"""检查临时上频带 track 的实际内容在重新分组后是否还站得住喵。"""

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import butter, sosfiltfilt

from .band_ownership import _spec
from .types import _SpeechCandidate


def high_peels(old: list[_SpeechCandidate], rate: int) -> bool:
    """判断这组旧 track 是不是「3 条常规 + 2 条窄带上频带剥离」的结构喵。

    只有正好 5 条、其中恰好 2 条带 `voxlock:blind_peel` 来源且能量几乎都在 3.2 kHz 以上、
    其余 3 条都是 sepformer 来源时才返回 True。
    """
    # 这些多出来的槽是在减去窄带前端之后提取的；普通的全频带第五个声音
    # 绝不能混进这种缩减里，所以先卡死 5 条喵。
    if len(old) != 5:
        return False
    count = 0
    for c in old:
        if "voxlock:blind_peel" in c.origins:
            power = abs(_spec(c.audio)) ** 2
            # peel 轨 3.2 kHz 以上的能量得占到 85% 以上，否则它不是上频带残留。
            if (
                not power.any()
                or power[round(3200 * 512 / rate) :].sum() < 0.85 * power.sum()
            ):
                return False
            count += 1
        elif not any(s.startswith("sepformer:") for s in c.origins):
            return False
    # 两条 peel 轨都合格、其余三条都是 sepformer 才算数喵。
    return count == 2


def _upper_band_agrees(sources: np.ndarray, views: np.ndarray, rate: int) -> bool:
    """检查每个独立视角在高频段是否和 sources 同相且够相关喵。

    用 6 阶 3500 Hz 高通滤出上频带，再按逐通道余弦相关比较；能量低于参考 1% 的
    通道当作听不见，不参与判定。
    """
    # 全频带比较在「把无关的齿音加给最响的朗读者」时也可能通过；缩减计数时
    # 要求每个独立对手都能在同一个朗读者身上以同相复现显著的上频带喵。
    sos = butter(6, 3500, fs=rate, btype="highpass", output="sos")
    high = sosfiltfilt(sos, sources)
    heard = sosfiltfilt(sos, views)
    norm = np.linalg.norm
    a = norm(high, axis=-1)[:, None]
    b = norm(heard, axis=-1)
    # 高频能量不到参考信号全频带 1% 的通道，视为听不见，直接放过。
    audible = np.maximum(a, b) > 0.01 * norm(sources, axis=-1)[:, None]
    correlation = (heard * high[:, None]).sum(-1) / np.maximum(a * b, 1e-12)
    # 上频带功率至少要能被解释掉三分之二，也就是相关系数大于 sqrt(2/3) 喵。
    return bool(np.all(~audible | (correlation > np.sqrt(2 / 3))))


def retains_guides(
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    sources: np.ndarray,
    views: np.ndarray,
    rate: int,
) -> bool:
    """检查重新组合出的每个 source 是否还保住了每条 guide 的内容喵。

    先看上频带是否一致，再用邻近频点估出来的传递函数逐条 guide 做重建误差检验；
    窄带 peel guide 的阈值放宽到 0.34，普通 guide 是 0.58。
    """
    if not _upper_band_agrees(sources, views, rate):
        return False

    # 把四个 speaker 分成两两一对，共有三种划分方式。每种重建只使用对应 cue
    # 之后的音频，也就是在轮流检验两两组合能不能解释原 mix 喵。
    def image(i, j):
        """取 views 里第 i 个 speaker 针对对手 j 的那张 image 喵。"""
        return views[i, [k for k in range(4) if k != i].index(j)]

    signals = [sources.sum(0)]
    for rival in (1, 2, 3):
        c, d = (i for i in (1, 2, 3) if i != rival)
        signals.append(image(0, rival) + image(rival, 0) + image(c, d) + image(d, c))
    return _explains_guides(mix, guides, signals, rate)


def _explains_guides(
    mix: np.ndarray,
    guides: list[_SpeechCandidate],
    signals: list[np.ndarray],
    rate: int,
) -> bool:
    """用同一个传递函数检查每条原轨能否由混音和每个子集重建。"""
    if (
        not isinstance(mix, np.ndarray)
        or mix.ndim != 1
        or len(mix) < 512
        or not guides
        or not signals
        or any(
            not isinstance(a, np.ndarray)
            or np.ma.isMaskedArray(a)
            or a.dtype.kind != "f"
            or a.shape != mix.shape
            or not np.isfinite(a).all()
            for a in (mix, *signals, *(c.audio for c in guides))
        )
    ):
        return False
    # 逐条 track 整体拟合对剥离过的音节不管用，因为它们的增益随时间和频率都在变。
    # 这里改用相邻频点来估传递函数，正在预测的那个频点要扣掉，哪怕在文件边界也一样喵。
    x = _spec(mix)
    kernel = np.ones((3, 5), dtype="float32")
    kernel[1, 2] = 0
    kernel /= kernel.sum()

    def neighbor(a):
        """用 3x5 的邻域卷积核做归一化平滑，中心频点为 0 所以等于不看自己喵。"""
        return convolve(a, kernel, mode="constant")

    power = np.maximum(1e-12, neighbor(abs(x) ** 2))

    observed = [x, *[_spec(s) for s in signals]]

    # 按约 0.32 秒一片统计能量，既保护很轻但局部重要的短语，也看总能量喵。
    def tiles(z):
        """把频谱按时间切成约 0.32 秒一片，返回每片的能量和喵。"""
        return np.array(
            [
                v.sum()
                for v in np.array_split(
                    z, max(1, round(len(mix) / (0.32 * rate))), axis=1
                )
            ]
        )

    for guide in guides:
        g = _spec(guide.audio)
        cross = g * x.conj()
        # 用邻域平滑后的互谱除以邻域功率，得到局部传递函数估计喵。
        transfer = (neighbor(cross.real) + 1j * neighbor(cross.imag)) / power
        energy = abs(g) ** 2
        # 窄带 peel guide 的误差容忍度放宽一些，普通 guide 更严格。
        narrow = "voxlock:blind_peel" in guide.origins
        threshold = 0.34 if narrow else 0.58

        signal = tiles(energy)
        if not np.isfinite(signal).all() or signal.sum() < 1e-12:
            return False
        for spec in observed:
            error = tiles(abs(g - transfer * spec) ** 2)
            # 总误差按阈值平方卡，单片的误差还允许比阈值再宽 0.16 的裕量喵。
            if (
                not np.isfinite(error).all()
                or error.sum() > threshold**2 * signal.sum()
                or np.any(
                    error
                    > (threshold + 0.16) ** 2 * np.maximum(signal, 0.03 * signal.max())
                )
            ):
                return False
    return True
