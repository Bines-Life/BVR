"""Embedding normalization, cosine scores, and agglomerative partitions."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.cluster.hierarchy import fcluster

from ..embedding import l2_normalize

SilhouetteScorer = Callable[
    [np.ndarray, np.ndarray, np.ndarray], tuple[float, np.ndarray]
]


def normalize_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    weights: Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings 必须是二维矩阵")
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
        if not np.all(np.isfinite(vector)) or np.any(vector <= 0.0):
            raise ValueError("weights 必须是有限正数")
    return normalized, vector


def cosine_distance(matrix: np.ndarray) -> np.ndarray:
    similarity = matrix @ matrix.T
    distance = np.clip(1.0 - similarity, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(distance, 0.0)
    return 0.5 * (distance + distance.T)


def remap_labels(labels: np.ndarray) -> np.ndarray:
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
    result: list[np.ndarray] = []
    for label in range(count):
        mask = labels == label
        if not np.any(mask):
            raise ValueError("聚类结果包含空簇")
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
    current = labels.copy()
    for _ in range(iterations):
        cluster_centroids = np.stack(centroids(matrix, current, weights, count))
        updated = np.argmax(matrix @ cluster_centroids.T, axis=1).astype(np.int64)
        if np.array_equal(updated, current):
            break
        if len(np.unique(updated)) != count:
            break
        current = updated
    return current


def silhouette_components(
    distance: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    count = len(np.unique(labels))
    if count <= 1:
        return np.full(len(labels), -2.0, dtype=np.float64)
    components = np.zeros(len(labels), dtype=np.float64)
    for index in range(len(labels)):
        label = labels[index]
        same = labels == label
        same[index] = False
        same_weight = float(np.sum(weights[same]))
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
    if count == 1:
        labels = np.zeros(len(matrix), dtype=np.int64)
        cluster_centroids = centroids(matrix, labels, weights, 1)
        score, components = silhouette_scorer(distance, labels, weights)
        return labels, cluster_centroids, score, components
    raw = fcluster(tree, t=count, criterion="maxclust").astype(np.int64) - 1
    if len(np.unique(raw)) != count:
        return None
    labels = remap_labels(raw)
    refined = refine_by_centroids(matrix, labels, weights, count)
    if len(np.unique(refined)) == count:
        refined = remap_labels(refined)
        refined_score, _ = silhouette_scorer(distance, refined, weights)
        original_score, _ = silhouette_scorer(distance, labels, weights)
        if refined_score > original_score + 1e-9:
            labels = refined
    labels = remap_labels(labels)
    cluster_centroids = centroids(matrix, labels, weights, count)
    score, components = silhouette_scorer(distance, labels, weights)
    return labels, cluster_centroids, score, components
