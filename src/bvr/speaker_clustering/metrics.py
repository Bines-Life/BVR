"""Embedding 归一化、cosine 距离/轮廓系数与层次聚类切分喵。"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster

from ..embedding import l2_normalize

# 轮廓系数打分的统一签名：`(distance, labels, weights) -> (总分, 逐点分量)`，
# 方便上层把自定义 scorer 注入 `partition`。
SilhouetteScorer = Callable[
    [np.ndarray, np.ndarray, np.ndarray], tuple[float, np.ndarray]
]


def normalize_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """把 embedding 整理成逐行 L2 归一化的 float32 矩阵，并校验权重喵。

    `weights` 为 `None` 时全部取 1.0；返回 `(归一化矩阵, 权重向量)`。
    矩阵不是二维、权重长度不匹配、或权重含非正/非有限值时抛 `ValueError`；空矩阵返回 (0, D) 与空权重。
    """
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings 必须是二维矩阵")
    # 空输入不能 `np.stack`，直接返回保持列数的空矩阵。
    if matrix.shape[0] == 0:
        return np.zeros((0, matrix.shape[1]), dtype=np.float32), np.zeros(
            0, dtype=np.float64
        )
    normalized = np.stack([l2_normalize(row) for row in matrix])
    if weights is None:
        vector = np.ones(len(normalized), dtype=np.float64)
    else:
        vector = np.asarray(weights, dtype=np.float64)
        if vector.shape != (len(normalized),):
            raise ValueError("weights 长度必须与 embeddings 一致")
        # 权重会用来加权求中心与轮廓值，负权重或 NaN 会让一切失去意义，必须拦住。
        if not np.all(np.isfinite(vector)) or np.any(vector <= 0.0):
            raise ValueError("weights 必须是有限正数")
    return normalized, vector


def cosine_distance(matrix: np.ndarray) -> np.ndarray:
    """由已归一化的行向量算成对 cosine 距离，返回对称的距离矩阵喵。

    距离裁到 `[0, 2]`，对角线强制为 0，再对称化一次消掉浮点误差。
    """
    similarity = matrix @ matrix.T
    distance = np.clip(1.0 - similarity, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(distance, 0.0)
    return 0.5 * (distance + distance.T)


def center_embeddings(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """去掉所有样本共享的均值方向并重新归一化，返回 `(中心化矩阵, 原均值)` 喵。

    深度声纹的余弦相似度常被全体 embedding 的共同方向抬高，去掉均值能把个体差异
    重新拉开。退化到零向量的行保留原单位向量，避免除零后整行失效。
    """
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings 必须是二维矩阵")
    if len(array) == 0:
        return (
            np.zeros_like(array, dtype=np.float32),
            np.zeros(array.shape[1], dtype=np.float32),
        )
    mean = array.mean(axis=0)
    delta = array - mean
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    centered = array.copy()
    valid = norms[:, 0] > 1e-12
    centered[valid] = delta[valid] / norms[valid]
    return (
        np.ascontiguousarray(centered, dtype=np.float32),
        np.ascontiguousarray(mean, dtype=np.float32),
    )


def should_center_embeddings(matrix: np.ndarray, *, min_ratio: float) -> bool:
    """判断平均向量是否强于各向同性噪声，值得做去公共均值喵。

    单位向量的随机均值模长期望约为 `1 / sqrt(dim)`。把实际模长乘以 `sqrt(dim)`
    得到相对倍数，只有明显高于噪声时才中心化，避免给随机噪声人为制造结构。
    """
    array = np.asarray(matrix, dtype=np.float64)
    if len(array) < 2 or array.ndim != 2:
        return False
    mean_norm = float(np.linalg.norm(array.mean(axis=0)))
    return bool(mean_norm * np.sqrt(array.shape[1]) >= float(min_ratio))


def remap_labels(labels: np.ndarray) -> np.ndarray:
    """按首次出现顺序把任意簇标签重排成 `0..k-1` 的连续整数喵。"""
    mapping: dict[int, int] = {}
    remapped = np.empty(len(labels), dtype=np.int64)
    for index, raw in enumerate(labels.tolist()):
        if raw not in mapping:
            mapping[raw] = len(mapping)
        remapped[index] = mapping[raw]
    return remapped


def centroids(
    matrix: np.ndarray, labels: np.ndarray, weights: np.ndarray, count: int
) -> tuple[np.ndarray, ...]:
    """按权重求每个簇的加权平均向量并 L2 归一化，返回长度 `count` 的元组喵。

    约定簇标签为 `0..count-1`；若某个标签没有任何样本会抛 `ValueError`。
    """
    result: list[np.ndarray] = []
    for label in range(count):
        mask = labels == label
        if not np.any(mask):
            raise ValueError("聚类结果包含空簇")
        # 用 float64 累加加权和再归一化，减少长录音下的大量样本累加误差。
        aggregated = np.sum(
            matrix[mask].astype(np.float64) * weights[mask, None], axis=0
        )
        result.append(l2_normalize(aggregated.astype(np.float32)))
    return tuple(result)


def refine_by_centroids(
    matrix: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    count: int,
    *,
    iterations: int = 5,
) -> np.ndarray:
    """以簇中心为依据做至多 `iterations` 轮重分配，返回细化后的标签喵。

    每轮把样本分给余弦相似度最高的簇中心；标签不再变化、或出现空簇时提前停止并保留上一轮结果。
    """
    current = labels.copy()
    for _ in range(iterations):
        cluster_centroids = np.stack(centroids(matrix, current, weights, count))
        updated = np.argmax(matrix @ cluster_centroids.T, axis=1).astype(np.int64)
        if np.array_equal(updated, current):
            break
        # 一旦重分配把某个簇掏空，这轮结果作废，直接用上一轮合法的划分。
        if len(np.unique(updated)) != count:
            break
        current = updated
    return current


def silhouette_components(
    distance: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """计算每个样本的加权轮廓系数分量，返回与样本数等长的数组喵。

    簇内平均距离 a 与最近异簇平均距离 b 都按样本权重加权；只有一簇时整体返回 -2.0 作标记值，
    分母过小（<= 1e-12）的退化点记为 0.0。
    """
    count = len(np.unique(labels))
    # 单簇没有“异簇”可比较，轮廓值无定义，统一填 -2.0 哨兵。
    if count <= 1:
        return np.full(len(labels), -2.0, dtype=np.float64)
    components = np.zeros(len(labels), dtype=np.float64)
    for index in range(len(labels)):
        label = labels[index]
        same = labels == label
        same[index] = False
        same_weight = float(np.sum(weights[same]))
        # 自己所在簇除自己外没有别的样本且权重为 0，a 无定义，分量记 0。
        if same_weight <= 0.0:
            components[index] = 0.0
            continue
        a = float(np.sum(distance[index, same] * weights[same]) / same_weight)
        b = float("inf")
        for other in range(count):
            if other == label:
                continue
            mask = labels == other
            other_weight = float(np.sum(weights[mask]))
            if other_weight <= 0.0:
                continue
            mean_distance = float(
                np.sum(distance[index, mask] * weights[mask]) / other_weight
            )
            b = min(b, mean_distance)
        denominator = max(a, b)
        components[index] = (b - a) / denominator if denominator > 1e-12 else 0.0
    return components


def weighted_silhouette(
    distance: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    """返回 `(加权平均轮廓系数, 逐点分量)` 喵；单簇时总分为 0.0，分量仍是 -2.0 哨兵。"""
    components = silhouette_components(distance, labels, weights)
    if len(np.unique(labels)) <= 1:
        return 0.0, components
    score = float(np.sum(components * weights) / np.sum(weights))
    return score, components


def partition(
    matrix: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
    tree: np.ndarray,
    count: int,
    *,
    silhouette_scorer: SilhouetteScorer = weighted_silhouette,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None:
    """把层次聚类树切成 `count` 簇并用簇中心细化，返回 `(labels, centroids, score, components)`喵。

    `count == 1` 直接给全 0 标签；切出来的簇数凑不齐 `count` 时返回 `None`。
    细化只有在轮廓分严格更高（超过 1e-9）时才采纳，免得越修越差。
    """
    if count == 1:
        labels = np.zeros(len(matrix), dtype=np.int64)
        cluster_centroids = centroids(matrix, labels, weights, 1)
        score, components = silhouette_scorer(distance, labels, weights)
        return labels, cluster_centroids, score, components
    # `fcluster` 的簇编号从 1 开始且不保证连续，减 1 后再重排成 0..count-1。
    raw = fcluster(tree, t=count, criterion="maxclust").astype(np.int64) - 1
    if len(np.unique(raw)) != count:
        return None
    labels = remap_labels(raw)
    refined = refine_by_centroids(matrix, labels, weights, count)
    if len(np.unique(refined)) == count:
        refined = remap_labels(refined)
        refined_score, _ = silhouette_scorer(distance, refined, weights)
        original_score, _ = silhouette_scorer(distance, labels, weights)
        # 只有明确更好才替换，打平就保留原始 AHC 划分。
        if refined_score > original_score + 1e-9:
            labels = refined
    labels = remap_labels(labels)
    cluster_centroids = centroids(matrix, labels, weights, count)
    score, components = silhouette_scorer(distance, labels, weights)
    return labels, cluster_centroids, score, components
