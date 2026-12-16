"""Unsupervised speaker clustering and speaker-count estimation.

This module operates on speaker embeddings only. It deliberately has no
dependency on the voiceprint gallery: the goal is to partition one recording
into distinct anonymous speakers, not to recognize enrolled identities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .embedding import l2_normalize

SPEAKER_COUNT_MODES = ("adaptive", "threshold")


@dataclass(frozen=True)
class SpeakerClusteringResult:
    """Result of clustering segment embeddings without registered identities."""

    labels: tuple[int, ...]
    centroids: tuple[np.ndarray, ...]
    num_speakers: int
    silhouette: float
    selection_score: float
    point_silhouettes: tuple[float, ...]
    candidate_scores: tuple[tuple[int, float], ...]
    estimated: bool
    method: str

    def summary(self) -> dict[str, object]:
        return {
            "num_speakers": self.num_speakers,
            "silhouette": round(float(self.silhouette), 6),
            "selection_score": round(float(self.selection_score), 6),
            "candidate_scores": [
                {
                    "speakers": int(count),
                    "selection_score": round(float(score), 6),
                }
                for count, score in self.candidate_scores
            ],
            "estimated": self.estimated,
            "method": self.method,
        }


@dataclass(frozen=True)
class PrototypeMatch:
    """Best and runner-up similarity for an embedding against prototypes."""

    index: int
    similarity: float
    competitor_index: int | None
    competitor_similarity: float | None
    margin: float | None


def _normalize_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    weights: Sequence[float] | None,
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


def _cosine_distance(matrix: np.ndarray) -> np.ndarray:
    similarity = matrix @ matrix.T
    distance = np.clip(1.0 - similarity, 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(distance, 0.0)
    return 0.5 * (distance + distance.T)


def _remap_labels(labels: np.ndarray) -> np.ndarray:
    mapping: dict[int, int] = {}
    remapped = np.empty(len(labels), dtype=np.int64)
    for index, raw in enumerate(labels.tolist()):
        if raw not in mapping:
            mapping[raw] = len(mapping)
        remapped[index] = mapping[raw]
    return remapped


def _centroids(
    matrix: np.ndarray, labels: np.ndarray, weights: np.ndarray, count: int
) -> tuple[np.ndarray, ...]:
    centroids: list[np.ndarray] = []
    for label in range(count):
        mask = labels == label
        if not np.any(mask):
            raise ValueError("聚类结果包含空簇")
        aggregated = np.sum(
            matrix[mask].astype(np.float64) * weights[mask, None], axis=0
        )
        centroids.append(l2_normalize(aggregated.astype(np.float32)))
    return tuple(centroids)


def _refine_by_centroids(
    matrix: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    count: int,
    *,
    iterations: int = 5,
) -> np.ndarray:
    current = labels.copy()
    for _ in range(iterations):
        centroids = np.stack(_centroids(matrix, current, weights, count))
        updated = np.argmax(matrix @ centroids.T, axis=1).astype(np.int64)
        if np.array_equal(updated, current):
            break
        if len(np.unique(updated)) != count:
            break
        current = updated
    return current


def _silhouette_components(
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


def _weighted_silhouette(
    distance: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    components = _silhouette_components(distance, labels, weights)
    if len(np.unique(labels)) <= 1:
        return 0.0, components
    score = float(np.sum(components * weights) / np.sum(weights))
    return score, components


def _partition(
    matrix: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
    tree: np.ndarray,
    count: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None:
    if count == 1:
        labels = np.zeros(len(matrix), dtype=np.int64)
        centroids = _centroids(matrix, labels, weights, 1)
        scores, components = _weighted_silhouette(distance, labels, weights)
        return labels, centroids, scores, components
    raw = fcluster(tree, t=count, criterion="maxclust").astype(np.int64) - 1
    if len(np.unique(raw)) != count:
        return None
    labels = _remap_labels(raw)
    refined = _refine_by_centroids(matrix, labels, weights, count)
    if len(np.unique(refined)) == count:
        refined = _remap_labels(refined)
        refined_score, _ = _weighted_silhouette(distance, refined, weights)
        original_score, _ = _weighted_silhouette(distance, labels, weights)
        if refined_score > original_score + 1e-9:
            labels = refined
    labels = _remap_labels(labels)
    centroids = _centroids(matrix, labels, weights, count)
    score, components = _weighted_silhouette(distance, labels, weights)
    return labels, centroids, score, components


def _coalesce_small_clusters(
    matrix: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
    labels: np.ndarray,
    count: int,
    min_weight_ratio: float,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None:
    total_weight = float(np.sum(weights))
    totals = [float(np.sum(weights[labels == label])) for label in range(count)]
    valid = [
        label
        for label, total in enumerate(totals)
        if total / total_weight >= min_weight_ratio
    ]
    if len(valid) == count:
        centroids = _centroids(matrix, labels, weights, count)
        score, components = _weighted_silhouette(distance, labels, weights)
        return labels, centroids, score, components
    if len(valid) < 2:
        return None
    all_centroids = _centroids(matrix, labels, weights, count)
    valid_centroids = np.stack([all_centroids[label] for label in valid])
    cleaned = _remap_labels(
        np.argmax(matrix @ valid_centroids.T, axis=1).astype(np.int64)
    )
    cleaned_count = len(np.unique(cleaned))
    if cleaned_count != len(valid):
        return None
    centroids = _centroids(matrix, cleaned, weights, cleaned_count)
    score, components = _weighted_silhouette(distance, cleaned, weights)
    return cleaned, centroids, score, components


def cluster_speaker_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    *,
    weights: Sequence[float] | None = None,
    num_speakers: int = -1,
    max_speakers: int = 8,
    min_silhouette: float = 0.10,
    min_cluster_weight_ratio: float = 0.05,
    complexity_penalty: float = 0.75,
    complete_linkage: bool = True,
) -> SpeakerClusteringResult:
    """Cluster anonymous speaker embeddings and estimate the speaker count.

    Complete-linkage agglomerative clustering is evaluated for every candidate
    cluster count. A duration-weighted cosine silhouette selects the partition;
    ``min_silhouette`` acts as the evidence barrier for choosing more than one
    speaker, and ``min_cluster_weight_ratio`` rejects tiny outlier clusters.
    A small-sample complexity penalty discourages isolated transition units
    from inflating the speaker count in short recordings.
    When ``num_speakers`` is positive, model selection is skipped and that
    count is forced.
    """
    if max_speakers < 1:
        raise ValueError("max_speakers must be positive")
    if not 0.0 <= min_silhouette <= 1.0:
        raise ValueError("min_silhouette must be between 0 and 1")
    if not 0.0 <= min_cluster_weight_ratio < 0.5:
        raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
    if complexity_penalty < 0.0:
        raise ValueError("complexity_penalty must not be negative")
    known_count = int(num_speakers)
    if known_count != -1 and known_count < 1:
        raise ValueError("num_speakers must be -1 or positive")

    matrix, weight_vector = _normalize_embeddings(embeddings, weights)
    sample_count = len(matrix)
    if sample_count == 0:
        return SpeakerClusteringResult(
            labels=(),
            centroids=(),
            num_speakers=0,
            silhouette=0.0,
            selection_score=0.0,
            point_silhouettes=(),
            candidate_scores=(),
            estimated=known_count == -1,
            method="complete-linkage+silhouette" if complete_linkage else "centroid",
        )
    if sample_count == 1:
        centroid = l2_normalize(matrix[0])
        return SpeakerClusteringResult(
            labels=(0,),
            centroids=(centroid,),
            num_speakers=1,
            silhouette=0.0,
            selection_score=0.0,
            point_silhouettes=(-2.0,),
            candidate_scores=((1, 0.0),),
            estimated=known_count == -1,
            method="complete-linkage+silhouette" if complete_linkage else "centroid",
        )

    linkage_method = "complete" if complete_linkage else "average"
    distance = _cosine_distance(matrix)
    if known_count == -1 and sample_count == 2:
        separation = float(distance[0, 1])
        balance = float(min(weight_vector) / np.sum(weight_vector))
        can_split = (
            max_speakers >= 2
            and separation >= min_silhouette
            and balance >= min_cluster_weight_ratio
        )
        pair_labels: tuple[int, ...]
        pair_centroids: tuple[np.ndarray, ...]
        pair_silhouettes: tuple[float, ...]
        pair_scores: tuple[tuple[int, float], ...]
        if can_split:
            pair_labels = (0, 1)
            pair_centroids = (l2_normalize(matrix[0]), l2_normalize(matrix[1]))
            pair_silhouettes = (1.0, 1.0)
            pair_score = 1.0
            pair_scores = ((2, pair_score),)
        else:
            pair_labels = (0, 0)
            pair_centroids = (l2_normalize(matrix[0] + matrix[1]),)
            pair_silhouettes = (-2.0, -2.0)
            pair_score = 0.0
            pair_scores = ()
        return SpeakerClusteringResult(
            labels=pair_labels,
            centroids=pair_centroids,
            num_speakers=len(pair_centroids),
            silhouette=pair_score,
            selection_score=pair_score,
            point_silhouettes=pair_silhouettes,
            candidate_scores=pair_scores,
            estimated=True,
            method=f"{linkage_method}-linkage+silhouette",
        )
    tree = linkage(squareform(distance, checks=False), method=linkage_method)

    if known_count > 0:
        forced = min(known_count, sample_count, max_speakers)
        partition = _partition(matrix, distance, weight_vector, tree, forced)
        if partition is None:
            raise ValueError("无法形成指定说话人数的聚类")
        labels, centroids, score, components = partition
        return SpeakerClusteringResult(
            labels=tuple(int(item) for item in labels),
            centroids=centroids,
            num_speakers=forced,
            silhouette=score,
            selection_score=score,
            point_silhouettes=tuple(float(item) for item in components),
            candidate_scores=((forced, score),),
            estimated=False,
            method=f"{linkage_method}-linkage",
        )

    maximum = min(max_speakers, sample_count - 1)
    scores_by_count: dict[int, tuple[float, float]] = {}
    best: tuple[int, np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None = (
        None
    )
    best_score = -2.0
    for count in range(2, maximum + 1):
        partition = _partition(matrix, distance, weight_vector, tree, count)
        if partition is None:
            continue
        labels, centroids, score, components = partition
        coalesced = _coalesce_small_clusters(
            matrix,
            distance,
            weight_vector,
            labels,
            count,
            min_cluster_weight_ratio,
        )
        if coalesced is None:
            continue
        labels, centroids, score, components = coalesced
        effective_count = len(centroids)
        selection_score = score - complexity_penalty * (
            (effective_count - 1) / sample_count
        )
        previous = scores_by_count.get(effective_count)
        if previous is None or selection_score > previous[1]:
            scores_by_count[effective_count] = (score, selection_score)
        if selection_score > best_score + 1e-9:
            best_score = selection_score
            best = (effective_count, labels, centroids, score, components)
        elif (
            abs(selection_score - best_score) <= 1e-9
            and best is not None
            and effective_count < best[0]
        ):
            best = (effective_count, labels, centroids, score, components)

    candidate_scores = sorted(
        (count, values[1]) for count, values in scores_by_count.items()
    )

    if best is None or best_score < min_silhouette:
        partition = _partition(matrix, distance, weight_vector, tree, 1)
        assert partition is not None
        labels, centroids, score, components = partition
        return SpeakerClusteringResult(
            labels=tuple(int(item) for item in labels),
            centroids=centroids,
            num_speakers=1,
            silhouette=score,
            selection_score=score,
            point_silhouettes=tuple(float(item) for item in components),
            candidate_scores=tuple(candidate_scores),
            estimated=True,
            method=f"{linkage_method}-linkage+silhouette",
        )

    count, labels, centroids, score, components = best
    return SpeakerClusteringResult(
        labels=tuple(int(item) for item in labels),
        centroids=centroids,
        num_speakers=count,
        silhouette=score,
        selection_score=best_score,
        point_silhouettes=tuple(float(item) for item in components),
        candidate_scores=tuple(candidate_scores),
        estimated=True,
        method=f"{linkage_method}-linkage+silhouette",
    )


def match_to_prototypes(
    embedding: np.ndarray, prototypes: Sequence[np.ndarray]
) -> PrototypeMatch | None:
    """Return the closest anonymous speaker prototype and its runner-up."""
    if not prototypes:
        return None
    vector = l2_normalize(embedding)
    normalized = np.stack([l2_normalize(item) for item in prototypes])
    similarities = normalized @ vector
    order = np.argsort(-similarities, kind="stable")
    top = int(order[0])
    top_score = float(similarities[top])
    if len(order) == 1:
        return PrototypeMatch(top, top_score, None, None, None)
    runner_up = int(order[1])
    runner_score = float(similarities[runner_up])
    return PrototypeMatch(
        index=top,
        similarity=top_score,
        competitor_index=runner_up,
        competitor_similarity=runner_score,
        margin=top_score - runner_score,
    )
