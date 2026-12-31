"""找出盲分离器时间起点变动后依然稳定的源分组喵。换不同偏移多次分离，只有每次都一致的组合才算数。"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .context import _DecomposerContext

# 模型固定输出三路流。这里列的是三路流的划分方式，不是预设的说话人数量。
# 被拆开的说话人每次可能落在不同槽位，稳定的合并结果比原始槽位编号更重要喵。
_GROUPS = {
    3: (((0,), (1,), (2,)),),
    2: (((0,), (1, 2)), ((1,), (0, 2)), ((2,), (0, 1))),
}


def separation_views(engine: _DecomposerContext, x: np.ndarray) -> list[np.ndarray]:
    """在几个不同的时间偏移下分离同一段音频，返回对齐到 `x` 的分离视图；条件不满足时返回空列表喵。"""
    sep = engine._blind_separator
    if sep is None:
        return []
    views = []
    # 三个互质的亚秒偏移，用来打散分帧边界与网格的对齐偏差。
    for seconds in (0.0, 0.213, 0.437):
        shift = round(seconds * engine.sample_rate)
        # 用静音填充，绝不做循环移位把结尾拼到开头，那样会伪造出本来没有的连续性喵。
        context = np.pad(x, (shift, round(0.45 * shift))) if shift else x
        streams = sep.separate(context)
        if (
            not isinstance(streams, (tuple, list, np.ndarray))
            or np.ma.isMaskedArray(streams)
            or (isinstance(streams, np.ndarray) and streams.ndim != 2)
            or len(streams) != 3
            or any(
                not isinstance(s, np.ndarray)
                or np.ma.isMaskedArray(s)
                or s.shape != context.shape
                or s.dtype.kind not in "fi"
                for s in streams
            )
        ):
            return []
        raw = np.column_stack([s[shift : shift + len(x)] for s in streams]).astype(
            float
        )
        if not np.isfinite(raw).all():
            return []
        # 用最小二乘拟合三路流到原信号的增益，把通道尺度和顺序的歧义消掉。
        gains, _, rank, _ = np.linalg.lstsq(raw, x, rcond=None)
        if rank < 1 or not np.all(np.isfinite(gains)):
            return []
        views.append((raw * gains).T.astype("float32"))
    return views


def _groups(raw: np.ndarray, count: int, reference_norm: float) -> list[np.ndarray]:
    """按 `_GROUPS` 里 `count` 对应的划分把三路流合并，丢掉合并后能量过弱的组合喵。"""
    result = []
    for grouping in _GROUPS[count]:
        arr = np.stack([raw[list(indices)].sum(axis=0) for indices in grouping])
        norm = np.linalg.norm(arr, axis=1)
        # 任一路能量低于参考的 10% 基本是空流，这种分组不能信。
        if np.min(norm) > 0.10 * reference_norm:
            result.append(arr)
    return result


def disputed_tiles(a: np.ndarray, b: np.ndarray, rate: int) -> np.ndarray:
    """按 0.32 秒小块比较两组估计，返回形状为 [路数, 块数] 的争议掩码喵。"""
    return tile_evidence(a, b, rate)[1]


def tile_evidence(
    a: np.ndarray, b: np.ndarray, rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回同一套分块下的有声掩码、争议掩码及两种估计的较大能量。"""
    # 整段 clip 相关性很好，也可能藏着丢字或串词，所以要逐块查。
    size = max(1, round(0.32 * rate))
    n = a.shape[1]
    pad = (-n) % size
    x, y = (np.pad(z, ((0, 0), (0, pad))).reshape(len(z), -1, size) for z in (a, b))
    ex, ey = (np.sum(z * z, axis=-1) for z in (x, y))
    energy = np.maximum(ex, ey)
    # 能量低于自身最大值 2.5% 的块视为静音，不参与判定。
    active = energy > 0.025 * energy.max(axis=1, keepdims=True)
    cross = (x * y).sum(axis=-1)
    # 两种不合格：相关性太差，或一边能量不到另一边的 14%。
    bad = (cross < 0.65 * np.sqrt(ex * ey)) | (np.minimum(ex, ey) < 0.14 * energy)
    return active, active & bad, energy


def _local_agreement(a: np.ndarray, b: np.ndarray, rate: int) -> bool:
    """两块估计在任何活跃小块上都不存在争议时返回真喵。"""
    return not np.any(disputed_tiles(a, b, rate))


def stable_groups(
    views: list[np.ndarray], x: np.ndarray, count: int, rate: int
) -> list[np.ndarray]:
    """返回对齐后的平均图像，并把最差源一致性最高的组合排在前面喵。"""
    return [
        np.mean(group, axis=0) for group in stable_observations(views, x, count, rate)
    ]


def stable_observations(
    views: list[np.ndarray], x: np.ndarray, count: int, rate: int
) -> list[list[np.ndarray]]:
    """保留每组单独的对齐估计，方便后续检查短事件；视图不足两个或匹配不全时返回空列表喵。"""
    if len(views) < 2:
        return []
    norm = float(np.linalg.norm(x))
    choices = [_groups(v, count, norm) for v in views]
    if not all(choices):
        return []
    options = []
    # 以第一个视图的每种分法为锚，在其余视图里找排列后相关性最高的配对。
    for first in choices[0]:
        matches = [first]
        weakest = 1.0
        for variants in choices[1:]:
            best_score = -1.0
            best = None
            for other in variants:
                corr = (first @ other.T) / np.maximum(
                    1e-12,
                    np.outer(
                        np.linalg.norm(first, axis=1), np.linalg.norm(other, axis=1)
                    ),
                )
                # 遍历通道排列，取最差那一路的相关性作为这一对视图的得分。
                for order in permutations(range(count)):
                    score = float(np.min(corr[np.arange(count), list(order)]))
                    if score > best_score:
                        best_score, best = score, other[list(order)]
            # 相关性低于 0.90 或局部小块有争议，就认为这次分离不可信，放弃该锚点。
            if (
                best is None
                or best_score < 0.90
                or not _local_agreement(first, best, rate)
            ):
                break
            matches.append(best)
            weakest = min(weakest, best_score)
        if len(matches) == len(views):
            options.append((weakest, matches))
    return [arr for _, arr in sorted(options, key=lambda item: -item[0])]


def one_dominant_stream(views: list[np.ndarray], x: np.ndarray) -> bool:
    """每个视图里都只有一路压倒性主导、其余几乎是零时返回真，说明其实只有单个源喵。"""
    if len(views) < 2:
        return False
    norm = np.linalg.norm(x)
    for view in views:
        sizes = np.linalg.norm(view, axis=1)
        best = int(np.argmax(sizes))
        # 最强那路要占原信号 85% 以上，其余各路加起来不超过 13%。
        if sizes[best] < 0.85 * norm or sizes.sum() - sizes[best] > 0.13 * norm:
            return False
        if (view[best] @ x) < 0.90 * sizes[best] * norm:
            return False
    return True
