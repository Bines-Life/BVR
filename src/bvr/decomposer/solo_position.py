"""当某个源存在真正的独唱段落时，用这些段落反推节目声像位置喵。"""

from __future__ import annotations

import numpy as np

from .program_positions import consistent_positions


def solo_positions(
    mid: np.ndarray, side: np.ndarray, rate: int
) -> tuple[float, float] | None:
    """从 mid/side 里找出独唱帧并估计两个声源的位置，返回升序位置对；证据不足时返回 `None`喵。"""
    size = max(1, round(0.2 * rate))
    stop = len(mid) // size * size
    # 至少要 10 个完整块才有统计意义，mid 和 side 长度还必须一致。
    if stop < 10 * size or len(mid) != len(side):
        return None
    a, b = (z[:stop].reshape(-1, size).astype(float) for z in (mid, side))
    energy = np.einsum("ij,ij->i", a, a)
    # 能量低于自身峰值 1.8% 的块当作静音，不参与统计。
    live = energy > max(1e-12, 0.018 * float(energy.max()))
    ratio = (a * b).sum(axis=1) / np.maximum(energy, 1e-12)
    error = b - ratio[:, None] * a
    # 残差能量不到原能量万分之一，说明该块几乎只有单一方向的声音，是候选独唱块。
    pure = live & ((error * error).sum(axis=1) < 0.0001 * energy)
    if np.count_nonzero(pure) < 3:
        return None
    p = float(np.median(ratio[pure]))
    # 独唱块的方向必须彼此一致，偏离中位数超过 0.025 或位置超出 [-1.01, 1.01] 就作废。
    if np.max(abs(ratio[pure] - p)) > 0.025 or abs(p) > 1.01:
        return None
    # 把已观测到的独唱位置抵消掉。剩下的图像按“与伴奏的局部互协方差尽量小”来缩放；
    # 还要在两段互不重叠、前景足够强的区段上分别复核喵。
    diff = b - p * a
    ex = (diff * diff).sum(axis=1)
    cross = (diff * a).sum(axis=1)
    active = live & (ex > max(1e-10, 0.035 * float(ex.max())))
    if active.sum() < 5:
        return None
    ids = np.flatnonzero(active)
    data = []
    # 全量一次、再对半拆两次，三条估计必须互相吻合才继续。
    for subset in (ids, *np.array_split(ids, 2)):
        den = float(cross[subset].sum())
        total = float(ex[subset].sum())
        if abs(den) < 0.4 * total:
            return None
        data.append(p + total / den)
    other = data[0]
    # 第二个方向要和前三个估计都接近，与 p 拉开至少 0.40，且仍在合法范围内。
    if (
        max(abs(q - other) for q in data[1:]) > 0.09
        or abs(other - p) < 0.40
        or abs(other) > 1.01
    ):
        return None
    # 镜头切换可能留下很长的独唱证据却把前景位置挪走。
    # 按每 3 块一组切片，推断出的第二方向明显偏离就一票否决喵。
    for chunk in np.array_split(ids, max(1, len(ids) // 3)):
        den = cross[chunk].sum()
        if abs(den) < 1e-10 or abs(p + ex[chunk].sum() / den - other) > 0.18:
            return None
    pair = min(p, other), max(p, other)
    # 最后按约 3 秒一段把整段立体声切开，确认这对位置在全时段都保持一致才交付。
    spans = np.array_split(
        np.stack((mid, side)), max(2, int(np.ceil(len(mid) / (3.0 * rate)))), axis=1
    )
    return pair if consistent_positions(spans, pair, rate) else None
