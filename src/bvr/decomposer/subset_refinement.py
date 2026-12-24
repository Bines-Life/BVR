"""用独立的二源、三源残差迭代精修同时语音的估计喵。

每一轮都要求估计在所有 k 人子集上重新出现，收敛不了就干脆不输出。
"""

from collections.abc import Callable, Iterator

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .recursive_four import _exclusions, _narrow, affinity, aligned_subset
from .speech_projection import project_speech


def seed_images(
    mix: np.ndarray,
    count: int,
    separate: Callable[[np.ndarray], np.ndarray | None],
    pair: WidebandSeparator,
    low: Callable[[np.ndarray], np.ndarray],
    rate: int,
) -> np.ndarray | None:
    """滚动地逐人剥离种子，构造 `count` 个初始源估计，条件不够就返回 `None` 喵。

    每个种子都要在错位时间、两人模型两种独立观测下都稳定复现，才被收下。
    """
    remaining = mix
    seeds = []
    # 给潜在锚点两种不同的时间起点，再加一个单独训练的两人模型。
    # 这里不用任何参考说话人或初始轨道。
    for _ in range(count - 3):
        a = separate(remaining)
        # 刻意错开编码器步长；零填充不会让语音在切口处绕回。
        shift = round(0.2363 * rate)
        shifted = separate(np.pad(remaining, (shift, round(0.1676 * rate))))
        other = pair.separate(remaining)
        if a is None or shifted is None or other is None:
            return None
        base = low(a)
        corr = affinity(base, low(shifted[:, shift : shift + len(mix)]))
        idx, slots = linear_sum_assignment(-corr)
        repeats = corr[idx, slots]
        witness = affinity(base, low(other)).max(1)
        k = int(np.argmax(repeats * witness))
        # 错位复现要 > 0.85，两人模型也要认得（> 0.68），两个条件都过才配当种子。
        if repeats[k] < 0.85 or witness[k] < 0.68:
            return None
        seed = project_speech(remaining, list(a), rate)[k]
        seeds.append(seed)
        remaining = remaining - seed
    rest = separate(remaining)
    return (
        None
        if rest is None
        else np.stack([*seeds, *project_speech(remaining, list(rest), rate)])
    )


def _estimate(
    mix: np.ndarray,
    y: np.ndarray,
    size: int,
    decode: Callable[[np.ndarray], np.ndarray | None],
    compare: Callable[[np.ndarray], np.ndarray],
    floor: float,
    rotation: int | None,
) -> np.ndarray | None:
    """按指定的 `size` 人一组轮流求解，再按人取平均得到新的估计喵。

    每一轮至少把每个人覆盖一次；`rotation` 为 `None` 时改用全部排除法取中位数。
    """
    if rotation is None:
        rows = _exclusions(mix, y, decode, compare, floor, size=size)
        return None if rows is None else np.median(rows, axis=1)
    # 在临时估计还远未收敛时，不枚举所有组合，只求每个人在每个频段至少被覆盖一次。
    order = np.roll(np.arange(len(y)), rotation).tolist()
    views: list[list[np.ndarray]] = [[] for _ in y]
    for i in range(0, len(y), size):
        group = (order + order)[i : i + size]
        raw = aligned_subset(mix, y, group, decode, compare, floor)
        if raw is None:
            return None
        for k, signal in zip(group, raw, strict=True):
            views[k].append(signal)
    return np.stack([np.mean(rows, axis=0) for rows in views])


def refine_subsets(
    mix: np.ndarray,
    count: int,
    narrow: SepFormerSeparator,
    pair: WidebandSeparator,
    rate: int,
) -> Iterator[np.ndarray]:
    """逐个产出通过校验的 `count` 路估计，每个估计都要在所有一二个对手组合下复现喵。

    只处理 4 人或 5 人场景；校验不过时直接结束迭代，不产出任何东西。
    """
    if count not in (4, 5):
        return
    # 5 阶 3300 Hz 低通，用来把宽带与窄带估计拉到同一频段上比较。
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(v):
        """零相位低通并转成 float32，省点内存喵。"""
        return sosfiltfilt(sos, v).astype("float32")

    def separate(x):
        """统一窄带模型的调用入口，省得每处都写 `_narrow` 喵。"""
        return _narrow(narrow, x)

    y = seed_images(mix, count, separate, pair, low, rate)
    if y is None:
        return
    # 早期比较只用来排除明显不对的源分配；
    # 越往后门限越高，要求所有两两组合、三三组合都落在同一批声音上。
    for epoch, floor in enumerate((0.22, 0.40, 0.65, 0.80, 0.86, 0.90, 0.90, 0.90)):
        # 任何一路的能量掉到混音的 6.5% 以下，说明它已经塌了，别继续迭代。
        if np.min(np.linalg.norm(y, axis=1)) < 0.065 * np.linalg.norm(mix):
            return
        rotation = epoch if epoch < 5 else None
        lo = _estimate(mix, y, 3, separate, low, floor, rotation)
        if lo is None:
            return
        hi = _estimate(mix, y, 2, pair.separate, lambda a: a, floor, rotation)
        if hi is None:
            return
        # 每个残差里都包含整份未解释的混合。在全部 k 人子集上，
        # 每个源参与了 k/count 次求解；若不加阻尼，同一份误差会被重复计入 count/k 次。
        delta = hi - y
        # 低频走三人模型修正（权重 3/count），高频走两人模型修正（权重 2/count）。
        y = y + (2 / count) * (delta - low(delta)) + (3 / count) * low(lo - y)
        if epoch in (4, 6, 7):
            # 用最小二乘把整体增益校准回混音的量级，增益必须在 (0.75, 1.3) 内。
            gains, _, rank, _ = np.linalg.lstsq(y.T.astype(float), mix, rcond=None)
            if rank != count or not np.all((gains > 0.75) & (gains < 1.3)):
                return
            calibrated = (y * gains[:, None]).astype("float32")
            if epoch == 4:
                y = calibrated  # 用全部子集之前先把混音电平调回来。
            else:
                yield calibrated
