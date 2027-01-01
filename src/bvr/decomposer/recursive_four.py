"""想要四人或五人分离时，把每种三人子集独立恢复一遍再互相验证喵。"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, sosfiltfilt

from ..separation import SepFormerSeparator
from ..separation.wideband import WidebandSeparator
from .shift_consensus import disputed_tiles
from .subset_progress import Pulse


def affinity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐行算两组向量的余弦相似度矩阵；分母夹了 1e-12 防零除喵。"""
    norm = np.linalg.norm
    return (a @ b.T) / np.maximum(1e-12, np.outer(norm(a, axis=1), norm(b, axis=1)))


def _narrow(
    separator: SepFormerSeparator, audio: np.ndarray, *, strict: bool = False
) -> np.ndarray | None:
    """用窄带 SepFormer 分出三路，输出形状必须是 (3, 样本) 且有限，否则 None 喵。"""
    readings = separator.separate(audio)
    if strict and (
        not isinstance(readings, (tuple, list, np.ndarray))
        or np.ma.isMaskedArray(readings)
        or (isinstance(readings, np.ndarray) and readings.ndim != 2)
        or len(readings) != 3
        or any(
            not isinstance(row, np.ndarray)
            or np.ma.isMaskedArray(row)
            or row.dtype.kind != "f"
            or row.shape != audio.shape
            for row in readings
        )
    ):
        return None
    raw = np.asarray(readings)
    if raw.shape != (3, len(audio)) or not np.isfinite(raw).all():
        return None
    gains, _, rank, _ = np.linalg.lstsq(raw.T.astype(float), audio, rcond=None)
    # rank 必须满 3，否则三路线性相关，混出来的结果不可信
    return (raw * gains[:, None]).astype("float32") if rank == 3 else None


def aligned_subset(
    x: np.ndarray,
    sources: np.ndarray,
    ids: list[int],
    separate: Callable,
    compare: Callable,
    minimum: float,
) -> np.ndarray | None:
    """从 mix 里减掉 `ids` 以外的源，只分离剩下这几个，再按最佳排列对齐回去喵。"""
    outside = [i for i in range(len(sources)) if i not in ids]
    raw = separate(x - sources[outside].sum(axis=0))
    if raw is None or raw.shape != (len(ids), len(x)) or not np.isfinite(raw).all():
        return None
    # compare 可以把波形映到别的空间再比，例如只比低频部分
    corr = affinity(compare(sources[ids]), compare(raw))
    # 最小化负相关矩阵 → 最大化总相似度的排列
    rows, slots = linear_sum_assignment(-corr)
    return raw[slots] if np.min(corr[rows, slots]) >= minimum else None


def _exclusions(
    x: np.ndarray,
    sources: np.ndarray,
    separate: Callable[[np.ndarray], np.ndarray | None],
    compare: Callable[[np.ndarray], np.ndarray],
    minimum: float,
    *,
    size: int = 3,
) -> np.ndarray | None:
    """轮流排除其他源、只从原混音减去竞争者来重估每个 size 人子集，返回形状 (源数, 子集数, 样本)喵。"""
    rows: list[list[np.ndarray]] = [[] for _ in sources]
    count = len(sources)
    # 枚举“去掉哪些源”，剩下的就是这次要重估的子集
    for excluded in combinations(range(count), count - size):
        others = [k for k in range(count) if k not in excluded]
        aligned = aligned_subset(x, sources, others, separate, compare, minimum)
        if aligned is None:
            return None
        for k, v in zip(others, aligned, strict=True):
            rows[k].append(v)
    return np.asarray(rows)


def cached_estimate(
    separator: WidebandSeparator, audio: np.ndarray, count: int
) -> np.ndarray | None:
    """仅从本地权重获取完整观测，保留遮罩和形状检查至合并前。"""
    result = separator.separate_cached(audio)
    if (
        not isinstance(result, np.ndarray)
        or np.ma.isMaskedArray(result)
        or result.dtype.kind != "f"
        or result.shape != (count, len(audio))
    ):
        return None
    # 观测将参与互相关和能量比较，有限的极端幅度也可能在平方后溢出。
    result = np.asarray(result)
    with np.errstate(over="ignore", invalid="ignore"):
        power = np.square(result).sum(axis=1)
    return result if np.isfinite(power).all() else None


def _anchor_slot(strength: np.ndarray, minimum: float) -> int | None:
    """按候选顺序打破双精度内的平局，所选候选本身仍须满足原门槛。"""
    best = float(strength.max())
    if not np.isfinite(best) or best < minimum:
        return None
    return int(np.argmax(strength >= max(minimum, best - 1e-12)))


def recursive_images(
    x: np.ndarray,
    guides: np.ndarray,
    wide: WidebandSeparator,
    narrow: SepFormerSeparator,
    rate: int,
    *,
    count: int = 4,
    local_only: bool = False,
    pulse: Pulse | None = None,
) -> np.ndarray | None:
    """递归地给 count 个（4 或 5）声源找锚点并验证，成功返回 (count, 样本) 波形，否则 None喵。"""
    # 5 阶 3300 Hz 低通，只保留窄带模型可信的频段来做交叉验证
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(a: np.ndarray) -> np.ndarray:
        """把波形低通到 3300 Hz 以下喵。"""
        return sosfiltfilt(sos, a).astype("float32")

    def independent(a: np.ndarray) -> np.ndarray | None:
        """只走窄带模型的独立分离视图喵。"""
        if pulse is not None:
            pulse(f"正在用窄带模型复核 {count} 人候选")
        return _narrow(narrow, a, strict=local_only)

    def separate(a: np.ndarray) -> np.ndarray | None:
        if pulse is not None:
            pulse(f"正在用宽带模型复核 {count} 人候选")
        # 复核已经可用的结果时，所有递归分离（含逐个排除的子集）均不得下载。
        return cached_estimate(wide, a, 3) if local_only else wide.separate(a)

    if count not in (4, 5):
        return None
    remaining = x
    seeds: list[np.ndarray] = []
    # 要比 3 人多出几个，就先逐个扣掉几个锚点源
    for k in range(count - 3):
        primary, witness = separate(remaining), independent(remaining)
        if primary is None or witness is None:
            return None
        # 第一轮只看 guide，之后把宽带分离结果也加进候选池
        pool = guides if not seeds else np.concatenate((guides, primary))
        if seeds:
            # 跟已有 seed 太像（相关 >= 0.28）的候选要剔掉，不然会重复扣同一个源
            pool = pool[abs(affinity(pool, np.stack(seeds))).max(1) < 0.28]
        if not len(pool):
            return None
        # 五人第二轮的 pool 在原始引导轨后面追加了宽带候选。两种模型
        # 若把同两人合成一条，其自相关也等于 1。用双精度累加再按原顺序
        # 解平局，避免 float32 归约误差让混合轨抢先一次扣掉两个人。
        dtype = np.float64 if seeds else np.float32
        old = low(pool).astype(dtype, copy=False)
        strength = np.minimum(
            affinity(old, low(primary).astype(dtype, copy=False)).max(1),
            affinity(old, low(witness).astype(dtype, copy=False)).max(1),
        )
        slot = _anchor_slot(strength, 0.80 if count == 5 and k == 0 else 0.85)
        if slot is None:
            return None
        anchor = pool[slot]
        seeds.append(anchor)
        remaining = remaining - anchor
    rest = separate(remaining)
    if rest is None:
        return None
    y = np.stack([*seeds, *rest])
    norm = np.linalg.norm
    # 空着的多余槽位或者没对上的残差可不是新的说话人。
    # 估计越收敛，要求的波形匹配就越严，所以门槛逐级抬高。
    minima = (0.50, 0.75, 0.88, 0.93) if count == 4 else (0.30, 0.55, 0.80, 0.85)
    for minimum in minima:
        # 任何一路能量不到原始混音 8% 就当作空槽，直接放弃
        if np.min(norm(y, axis=1)) < 0.08 * norm(x):
            return None
        views = _exclusions(x, y, separate, lambda a: a, minimum)
        if views is None:
            return None
        if pulse is not None:
            pulse(f"正在合并 {count} 人候选的分离结果")
        y = np.median(views, axis=1)

    # 窄带模型从没见过孤立的目标，它必须在任意两个竞争者都在场的情况下也能把目标找回来。
    views = _exclusions(x, y, independent, low, 0.90)
    if views is None:
        return None
    if pulse is not None:
        pulse(f"正在交叉核对 {count} 人候选")
    base = low(y)
    disputes = [disputed_tiles(base, low(v), rate) for v in views.transpose(1, 0, 2)]
    # 五人假设里有 6 个不同的三元组包含每个声音，四人则是 4 个；
    # 只要某个局部 tile 反复有分歧就否决这套假设。
    if np.any(np.sum(disputes, axis=0) > (1 if count == 5 else 0)):
        return None
    # 只在测过的低频频段使用独立中位数视图，更高频率全来自 16 kHz 分离器。
    # 没被解释的能量继续留在 background 里。
    return y + low(np.median(views, axis=1) - y)
