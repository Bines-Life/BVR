"""拿未经改动的三路混音去佐证残差分离出来的结果喵。"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles
from .sung_evidence import correlation


def anchor_strength(anchor: np.ndarray, views: list[np.ndarray]) -> float:
    """anchor 必须在每个视图里都有唯一且明显的波形匹配，返回最差视图的相关系数，不合格为 0.0 喵。"""
    score = 1.0
    for view in views:
        aff = [correlation(anchor, z) for z in view]
        k = int(np.argmax(aff))
        # 最佳匹配 >= 0.90、其他路串扰 <= 0.18、波形偏差 <= 42%，缺一不可
        if (
            aff[k] < 0.90
            or max(abs(v) for i, v in enumerate(aff) if i != k) > 0.18
            or np.linalg.norm(anchor - view[k]) > 0.42 * np.linalg.norm(view[k])
        ):
            return 0.0
        score = min(score, aff[k])
    return score


def corroborated(
    x: np.ndarray, sources: np.ndarray, views: list[np.ndarray], rate: int
) -> bool:
    """三路来源同时在视图里对齐成功、又能解释原始混音，才算被佐证喵。"""
    return aligned_observations(sources, views, rate) is not None and explains_mixture(
        x, sources, rate
    )


def aligned_observations(
    sources: np.ndarray, views: list[np.ndarray], rate: int
) -> list[np.ndarray] | None:
    """把每个视图排列对齐到三路 sources，返回对齐后的视图列表；有视图明显对不上就 None 喵。"""
    if len(views) < 3 or len(sources) != 3:
        return None
    # 每个视图整段只用一个固定排列。两个错位的运行必须在每个活跃 tile 上都跟独立估计一致。
    # 单次运行把某个字词漏进空槽位，倒不一定要把已经验证的说话人否定掉。
    aligned = []
    disputes = []
    for view in views:
        norm = np.outer(np.linalg.norm(sources, axis=1), np.linalg.norm(view, axis=1))
        corr = (sources @ view.T) / np.maximum(1e-12, norm)
        # 挑让三路里最差那路也最高的排列
        order = max(
            permutations(range(3)),
            key=lambda o: min(corr[i, j] for i, j in enumerate(o)),
        )
        match = corr[:, list(order)]
        # 对角线（自身匹配）都 >= 0.90，非对角线（互相串扰）都 <= 0.20
        if (
            np.min(np.diag(match)) < 0.90
            or np.max(abs(match[~np.eye(3, dtype=bool)])) > 0.20
        ):
            return None
        ordered = view[list(order)]
        aligned.append(ordered)
        disputes.append(disputed_tiles(sources, ordered, rate))
    # 超过一半视图在同一 tile 上有分歧就否决
    if np.any(np.sum(disputes, axis=0) * 2 >= len(views)):
        return None
    return aligned


def _powers(x: np.ndarray, residual: np.ndarray, rate: int):
    """320 毫秒分帧，末尾补零。窗口检查保留峰功率 1% 的静音下限。"""
    width = round(0.32 * rate)

    def energy(z):
        return (np.pad(z, (0, -len(z) % width)).reshape(-1, width) ** 2).sum(axis=1)

    power = energy(x)
    rem = energy(residual)
    return power, rem, 0.09 * np.maximum(power, 0.01 * power.max())


def unexplained_regions(
    x: np.ndarray, residual: np.ndarray, rate: int
) -> list[tuple[float, float]]:
    """找出与最终混音检查相同的超限窗，两端各保留一个 80 ms 短音窗。"""
    _, rem, limit = _powers(x, residual, rate)
    width = round(0.32 * rate)
    return [
        (
            max(0.0, i * width / rate - 0.08),
            min(len(x) / rate, (i + 1) * width / rate + 0.08),
        )
        for i in np.flatnonzero(rem > limit).tolist()
    ]


def explains_mixture(x: np.ndarray, sources: np.ndarray, rate: int) -> bool:
    """检查 sources 之和能否解释混音 x：残差总能量 <= 4%，且逐帧残差 <= 混音帧功率的 9% 喵。"""
    power, rem, limit = _powers(x, x - sources.sum(axis=0), rate)
    return bool(rem.sum() <= 0.04 * power.sum() and np.all(rem <= limit))
