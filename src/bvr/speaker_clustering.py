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
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import squareform

from .embedding import l2_normalize

SPEAKER_COUNT_MODES = ("adaptive", "threshold")
CLUSTERING_COUNT_MODES = ("silhouette", "spectral")
_CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES = 300
_SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN = 0.12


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
    eigengap: float | None = None
    alternative_scores: tuple[tuple[str, float], ...] = ()
    candidate_speaker_counts: tuple[int, ...] = ()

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
            "eigengap": (
                round(float(self.eigengap), 6)
                if self.eigengap is not None
                else None
            ),
            "alternative_scores": [
                {"method": name, "silhouette": round(float(score), 6)}
                for name, score in self.alternative_scores
            ],
            "candidate_speaker_counts": list(self.candidate_speaker_counts),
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


def _spectral_embedding(
    matrix: np.ndarray,
    max_speakers: int,
    *,
    neighbors: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    sample_count = len(matrix)
    # With only 32--50 slot embeddings a fixed 30-neighbour graph is almost
    # complete and can erase every spectral gap except K=1. Scale the
    # neighbourhood with the sample count while keeping enough neighbours to
    # connect each legitimate speaker cluster.
    neighbor_count = min(
        neighbors,
        max(8, sample_count // 6),
        sample_count - 1,
    )
    normalized = matrix.astype(np.float64, copy=False)
    neighbor_indices = np.empty(
        (sample_count, neighbor_count), dtype=np.int64
    )
    neighbor_similarities = np.empty(
        (sample_count, neighbor_count), dtype=np.float64
    )
    block_size = 256
    for start in range(0, sample_count, block_size):
        end = min(sample_count, start + block_size)
        block = normalized[start:end] @ normalized.T
        for row in range(end - start):
            block[row, start + row] = -np.inf
        indices = np.argpartition(
            -block, neighbor_count - 1, axis=1
        )[:, :neighbor_count]
        neighbor_indices[start:end] = indices
        neighbor_similarities[start:end] = np.take_along_axis(
            block, indices, axis=1
        )

    rows = np.repeat(np.arange(sample_count), neighbor_count)
    columns = neighbor_indices.ravel()
    similarities = np.clip(neighbor_similarities.ravel(), -1.0, 1.0)
    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    scales = np.maximum(
        distances.reshape(sample_count, neighbor_count).max(axis=1),
        1e-3,
    )
    affinity_values = np.exp(
        -(distances * distances)
        / (scales[rows] * scales[columns] + 1e-12)
    )
    affinity = csr_matrix(
        (affinity_values, (rows, columns)),
        shape=(sample_count, sample_count),
        dtype=np.float64,
    )
    affinity = affinity.maximum(affinity.T)
    affinity.setdiag(0.0)
    affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    inverse_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    normalized_affinity = (
        diags(inverse_sqrt) @ affinity @ diags(inverse_sqrt)
    )
    rank = min(max_speakers + 1, sample_count - 1)
    eigenvalues, eigenvectors = eigsh(
        normalized_affinity,
        k=rank,
        which="LA",
        # Local graphs can have exactly repeated unit eigenvalues (one per
        # disconnected speaker cluster). A loose Lanczos tolerance can stop
        # before all multiplicities are resolved and drop a real speaker.
        tol=1e-10,
        maxiter=max(1000, sample_count * 5),
    )
    order = np.argsort(-eigenvalues)
    return eigenvalues[order], eigenvectors[:, order]


def _spectral_partition(
    eigenvectors: np.ndarray,
    count: int,
    distance: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    embedding = eigenvectors[:, :count]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / np.maximum(norms, 1e-12)
    best: tuple[np.ndarray, float, np.ndarray] | None = None
    for seed in (0, 1, 2):
        raw_labels: np.ndarray | None
        try:
            _, raw_labels = kmeans2(
                normalized,
                count,
                iter=50,
                minit="++",
                seed=seed,
                missing="raise",
            )
        except (ClusterError, ValueError):
            raw_labels = None
        if raw_labels is None:
            continue
        labels = _remap_labels(np.asarray(raw_labels, dtype=np.int64))
        if len(np.unique(labels)) != count:
            continue
        score, components = _weighted_silhouette(distance, labels, weights)
        if best is None or score > best[1]:
            best = (labels, score, components)
    return best


def cluster_speaker_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    num_speakers: int = -1,
    max_speakers: int = 8,
    min_silhouette: float = 0.10,
    min_cluster_weight_ratio: float = 0.05,
    complexity_penalty: float = 0.75,
    count_mode: str = "silhouette",
    min_eigengap: float = 0.01,
    relative_eigengap_ratio: float = 0.15,
    max_eigengap_candidates: int = 3,
    spectral_neighbors: int = 30,
    complete_linkage: bool = True,
) -> SpeakerClusteringResult:
    """Cluster anonymous speaker embeddings and estimate the speaker count.

    Complete-linkage agglomerative clustering is evaluated for every candidate
    cluster count. A duration-weighted cosine silhouette selects the partition;
    ``min_silhouette`` acts as the evidence barrier for choosing more than one
    speaker, and ``min_cluster_weight_ratio`` rejects tiny outlier clusters.
    A small-sample complexity penalty discourages isolated transition units
    from inflating the speaker count in short recordings.
    In ``spectral`` mode, a local-scaling k-nearest-neighbor affinity graph
    estimates the count from the largest normalized-Laplacian eigengap. AHC
    and spectral k-means partitions are then compared at that count using
    weighted silhouette, keeping whichever partition is cleaner. When the
    graph supplies no usable multi-speaker gap, representative evaluation
    falls back to duration-weighted silhouette selection instead of forcing
    one speaker. When ``num_speakers`` is positive, model selection is skipped
    and that count is forced.
    """
    if max_speakers < 1:
        raise ValueError("max_speakers must be positive")
    if not 0.0 <= min_silhouette <= 1.0:
        raise ValueError("min_silhouette must be between 0 and 1")
    if not 0.0 <= min_cluster_weight_ratio < 0.5:
        raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
    if complexity_penalty < 0.0:
        raise ValueError("complexity_penalty must not be negative")
    if count_mode not in CLUSTERING_COUNT_MODES:
        raise ValueError("count_mode must be silhouette or spectral")
    if min_eigengap < 0.0:
        raise ValueError("min_eigengap must not be negative")
    if not 0.0 <= relative_eigengap_ratio <= 1.0:
        raise ValueError("relative_eigengap_ratio must be between 0 and 1")
    if spectral_neighbors < 2:
        raise ValueError("spectral_neighbors must be at least 2")
    if max_eigengap_candidates < 1:
        raise ValueError("max_eigengap_candidates must be positive")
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

    if count_mode == "spectral" and sample_count >= 32:
        max_count = min(max_speakers, sample_count - 2)
        if max_count >= 1:
            eigenvalues, eigenvectors = _spectral_embedding(
                matrix,
                max_count,
                neighbors=spectral_neighbors,
            )
            gaps = eigenvalues[:-1] - eigenvalues[1:]
            top_index = int(np.argmax(gaps))
            top_gap = float(gaps[top_index])
            gap_cutoff = max(
                min_eigengap,
                relative_eigengap_ratio * max(0.0, top_gap),
            )
            eligible = sorted(
                (
                    (float(gaps[count - 1]), count)
                    for count in range(2, max_count + 1)
                    if float(gaps[count - 1]) >= gap_cutoff
                ),
                reverse=True,
            )[:max_eigengap_candidates]
            eligible_counts = {count for _, count in eligible}

            def evaluate_count(
                candidate_count: int,
            ) -> tuple[
                np.ndarray,
                float,
                np.ndarray,
                str,
                tuple[tuple[str, float], ...],
            ] | None:
                alternatives: dict[
                    str, tuple[np.ndarray, float, np.ndarray]
                ] = {}
                ahc_partition = _partition(
                    matrix, distance, weight_vector, tree, candidate_count
                )
                if ahc_partition is not None:
                    ahc_labels, _, ahc_score, ahc_components = ahc_partition
                    ahc_totals = [
                        float(np.sum(weight_vector[ahc_labels == label]))
                        for label in range(candidate_count)
                    ]
                    if (
                        min(ahc_totals) / float(np.sum(weight_vector))
                        >= min_cluster_weight_ratio
                    ):
                        alternatives["ahc"] = (
                            ahc_labels,
                            ahc_score,
                            ahc_components,
                        )
                spectral_partition = _spectral_partition(
                    eigenvectors,
                    candidate_count,
                    distance,
                    weight_vector,
                )
                if spectral_partition is not None:
                    spectral_labels, spectral_score, spectral_components = (
                        spectral_partition
                    )
                    spectral_totals = [
                        float(np.sum(weight_vector[spectral_labels == label]))
                        for label in range(candidate_count)
                    ]
                    if (
                        min(spectral_totals) / float(np.sum(weight_vector))
                        >= min_cluster_weight_ratio
                    ):
                        alternatives["spectral"] = (
                            spectral_labels,
                            spectral_score,
                            spectral_components,
                        )
                if not alternatives:
                    return None
                alternatives_list = sorted(
                    alternatives.items(), key=lambda item: item[1][1]
                )
                method_name, chosen_partition = max(
                    alternatives_list, key=lambda item: item[1][1]
                )
                (
                    partition_labels,
                    partition_score,
                    partition_components,
                ) = chosen_partition
                alternative_scores = tuple(
                    (name, float(values[1]))
                    for name, values in alternatives_list
                )
                return (
                    partition_labels,
                    float(partition_score),
                    partition_components,
                    method_name,
                    alternative_scores,
                )

            best_choice: tuple[
                float,
                int,
                str,
                np.ndarray,
                np.ndarray,
                float,
                tuple[tuple[str, float], ...],
            ] | None = None
            for gap_value, candidate_count in (
                eligible if top_index != 0 else ()
            ):
                evaluated = evaluate_count(candidate_count)
                if evaluated is None:
                    continue
                (
                    partition_labels,
                    partition_score,
                    partition_components,
                    method_name,
                    alternative_scores,
                ) = evaluated
                if best_choice is None or partition_score > best_choice[0] + 1e-9:
                    best_choice = (
                        partition_score,
                        candidate_count,
                        method_name,
                        partition_labels,
                        partition_components,
                        gap_value,
                        alternative_scores,
                    )
            if best_choice is not None:
                (
                    best_score,
                    best_count,
                    best_name,
                    best_labels,
                    best_components,
                    selected_gap,
                    best_alternatives,
                ) = best_choice
                candidate_counts = set(eligible_counts)
                if best_score >= min_silhouette and best_count > 2:
                    # Local-scaling spectral gaps can over-split one dense,
                    # acoustically drifting speaker cluster while skipping a
                    # compact lower-count split. Compare only skipped counts
                    # and require a substantial silhouette advantage so strong
                    # multi-speaker gap evidence remains authoritative.
                    override = None
                    for candidate_count in range(2, best_count):
                        if candidate_count in eligible_counts:
                            continue
                        evaluated = evaluate_count(candidate_count)
                        if evaluated is None:
                            continue
                        (
                            partition_labels,
                            partition_score,
                            partition_components,
                            method_name,
                            alternative_scores,
                        ) = evaluated
                        if (
                            partition_score
                            < best_score
                            + _SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN
                            - 1e-9
                        ):
                            continue
                        if override is None or partition_score > override[0] + 1e-9:
                            override = (
                                partition_score,
                                candidate_count,
                                method_name,
                                partition_labels,
                                partition_components,
                                float(gaps[candidate_count - 1]),
                                alternative_scores,
                            )
                    if override is not None:
                        (
                            best_score,
                            best_count,
                            best_name,
                            best_labels,
                            best_components,
                            selected_gap,
                            best_alternatives,
                        ) = override
                        best_name = f"{best_name}-lower-count-override"
                        candidate_counts.add(best_count)
                if best_score < min_silhouette:
                    labels = np.zeros(sample_count, dtype=np.int64)
                    centroids = _centroids(
                        matrix, labels, weight_vector, 1
                    )
                    return SpeakerClusteringResult(
                        labels=tuple(int(item) for item in labels),
                        centroids=centroids,
                        num_speakers=1,
                        silhouette=0.0,
                        selection_score=0.0,
                        point_silhouettes=tuple(
                            -2.0 for _ in range(sample_count)
                        ),
                        candidate_scores=((best_count, best_score),),
                        estimated=True,
                        method=(
                            "spectral-eigengap+"
                            "single-speaker-fallback"
                        ),
                        eigengap=selected_gap,
                        alternative_scores=best_alternatives,
                        candidate_speaker_counts=tuple(
                            sorted(candidate_counts)
                        ),
                    )
                labels = _remap_labels(best_labels)
                centroids = _centroids(
                    matrix, labels, weight_vector, best_count
                )
                return SpeakerClusteringResult(
                    labels=tuple(int(item) for item in labels),
                    centroids=centroids,
                    num_speakers=best_count,
                    silhouette=best_score,
                    selection_score=best_score,
                    point_silhouettes=tuple(
                        float(item) for item in best_components
                    ),
                    candidate_scores=((best_count, best_score),),
                    estimated=True,
                    method=f"spectral-eigengap+{best_name}",
                    eigengap=selected_gap,
                    alternative_scores=best_alternatives,
                    candidate_speaker_counts=tuple(
                        sorted(candidate_counts)
                    ),
                )

    maximum = min(max_speakers, sample_count - 1)
    scores_by_count: dict[int, float] = {}
    best: tuple[int, np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None = (
        None
    )
    best_score = -2.0
    for count in range(2, maximum + 1):
        partition = _partition(matrix, distance, weight_vector, tree, count)
        if partition is None:
            continue
        labels, centroids, score, components = partition
        totals = [
            float(np.sum(weight_vector[labels == label])) for label in range(count)
        ]
        if min(totals) / float(np.sum(weight_vector)) < min_cluster_weight_ratio:
            continue
        selection_score = score - complexity_penalty * ((count - 1) / sample_count)
        scores_by_count[count] = selection_score
        if selection_score > best_score + 1e-9:
            best_score = selection_score
            best = (count, labels, centroids, score, components)
        elif (
            abs(selection_score - best_score) <= 1e-9
            and best is not None
            and count < best[0]
        ):
            best = (count, labels, centroids, score, components)

    candidate_scores = sorted(scores_by_count.items())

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


def cluster_constrained_speaker_embeddings(
    embeddings: Sequence[np.ndarray] | np.ndarray,
    groups: Sequence[object],
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    max_speakers: int = 8,
) -> SpeakerClusteringResult:
    """Cluster local stems while forbidding same-window rows from merging.

    This is used for windowed blind separation: every local separation pass can
    contain a distinct set of up to three speakers, so two rows from the same
    window are cannot-link constraints. Agglomerative merging only combines
    clusters with disjoint window sets, and the weighted silhouette chooses the
    final count from the constrained merge path.
    """
    if max_speakers < 1:
        raise ValueError("max_speakers must be positive")
    matrix, weight_vector = _normalize_embeddings(embeddings, weights)
    group_keys = list(groups)
    if len(group_keys) != len(matrix):
        raise ValueError("groups 长度必须与 embeddings 一致")
    sample_count = len(matrix)
    method = "constrained-agglomerative+silhouette"
    if sample_count == 0:
        return SpeakerClusteringResult(
            labels=(),
            centroids=(),
            num_speakers=0,
            silhouette=0.0,
            selection_score=0.0,
            point_silhouettes=(),
            candidate_scores=(),
            estimated=True,
            method=method,
        )
    if sample_count == 1:
        return SpeakerClusteringResult(
            labels=(0,),
            centroids=(l2_normalize(matrix[0]),),
            num_speakers=1,
            silhouette=0.0,
            selection_score=0.0,
            point_silhouettes=(-2.0,),
            candidate_scores=((1, 0.0),),
            estimated=True,
            method=method,
        )

    distance = _cosine_distance(matrix)
    centroids = [l2_normalize(row) for row in matrix]
    members = [[index] for index in range(sample_count)]
    group_sets = [{group_keys[index]} for index in range(sample_count)]
    active = list(range(sample_count))
    snapshots: dict[
        int,
        tuple[np.ndarray, tuple[np.ndarray, ...]],
    ] = {}

    def store_snapshot() -> None:
        count = len(active)
        if not 2 <= count <= max_speakers:
            return
        labels = np.empty(sample_count, dtype=np.int64)
        for position, cluster_index in enumerate(active):
            for member in members[cluster_index]:
                labels[member] = position
        snapshots[count] = (
            labels,
            tuple(centroids[index] for index in active),
        )

    if sample_count <= _CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES:
        store_snapshot()
        while len(active) > 1:
            best_similarity = -2.0
            best_pair: tuple[int, int] | None = None
            for left_position in range(len(active)):
                left = active[left_position]
                for right_position in range(left_position + 1, len(active)):
                    right = active[right_position]
                    if group_sets[left] & group_sets[right]:
                        continue
                    similarity = float(
                        np.dot(centroids[left], centroids[right])
                    )
                    if (
                        similarity > best_similarity + 1e-12
                        or (
                            abs(similarity - best_similarity) <= 1e-12
                            and best_pair is not None
                            and (left, right) < best_pair
                        )
                    ):
                        best_similarity = similarity
                        best_pair = (left, right)
            if best_pair is None:
                break
            left, right = best_pair
            members[left].extend(members[right])
            group_sets[left].update(group_sets[right])
            aggregated = np.sum(
                matrix[members[left]].astype(np.float64)
                * weight_vector[members[left], None],
                axis=0,
            )
            centroids[left] = l2_normalize(aggregated.astype(np.float32))
            active.remove(right)
            store_snapshot()

    if not snapshots:
        method = "constrained-kmeans+silhouette"
        group_rows: dict[object, list[int]] = {}
        for index, key in enumerate(group_keys):
            group_rows.setdefault(key, []).append(index)
        min_count = min(
            max(1, max(len(rows) for rows in group_rows.values())),
            max_speakers,
        )
        max_count = min(max_speakers, sample_count)
        global_direction = l2_normalize(
            np.mean(matrix, axis=0).astype(np.float32)
        )
        first_index = int(np.argmin(matrix @ global_direction))
        for count in range(min_count, max_count + 1):
            centers = [matrix[first_index]]
            while len(centers) < count:
                center_matrix = np.stack(centers)
                similarities = np.max(matrix @ center_matrix.T, axis=1)
                centers.append(matrix[int(np.argmin(similarities))])
            center_matrix = np.stack(centers)
            labels = np.zeros(sample_count, dtype=np.int64)
            for _ in range(20):
                previous = labels.copy()
                for indices in group_rows.values():
                    similarities = matrix[indices] @ center_matrix.T
                    if len(indices) <= count:
                        rows, columns = linear_sum_assignment(-similarities)
                        for row, column in zip(rows, columns):
                            labels[indices[int(row)]] = int(column)
                    else:
                        used: set[int] = set()
                        order = np.argsort(
                            -np.max(similarities, axis=1), kind="stable"
                        )
                        for row in order.tolist():
                            available = [
                                cluster
                                for cluster in range(count)
                                if cluster not in used
                            ]
                            if available:
                                cluster = max(
                                    available,
                                    key=lambda item: similarities[row, item],
                                )
                                used.add(cluster)
                            else:
                                cluster = int(
                                    np.argmax(similarities[row])
                                )
                            labels[indices[row]] = cluster
                for cluster in range(count):
                    mask = labels == cluster
                    if np.any(mask):
                        aggregated = np.sum(
                            matrix[mask].astype(np.float64)
                            * weight_vector[mask, None],
                            axis=0,
                        )
                        center_matrix[cluster] = l2_normalize(
                            aggregated.astype(np.float32)
                        )
                    else:
                        similarities = np.max(
                            matrix @ center_matrix.T, axis=1
                        )
                        center_matrix[cluster] = matrix[
                            int(np.argmin(similarities))
                        ]
                if np.array_equal(previous, labels):
                    break
            if len(np.unique(labels)) != count:
                continue
            snapshots[count] = (
                labels,
                _centroids(matrix, labels, weight_vector, count),
            )

    if not snapshots:
        labels = np.zeros(sample_count, dtype=np.int64)
        centroids_tuple = _centroids(matrix, labels, weight_vector, 1)
        score, components = _weighted_silhouette(
            distance, labels, weight_vector
        )
        return SpeakerClusteringResult(
            labels=tuple(0 for _ in range(sample_count)),
            centroids=centroids_tuple,
            num_speakers=1,
            silhouette=score,
            selection_score=score,
            point_silhouettes=tuple(float(item) for item in components),
            candidate_scores=((1, score),),
            estimated=True,
            method=method,
        )

    candidates: list[
        tuple[
            float,
            int,
            np.ndarray,
            tuple[np.ndarray, ...],
            np.ndarray,
        ]
    ] = []
    for count in sorted(snapshots):
        labels, centroids_tuple = snapshots[count]
        score, components = _weighted_silhouette(
            distance, labels, weight_vector
        )
        candidates.append(
            (score, count, labels, centroids_tuple, components)
        )
    score, count, labels, centroids_tuple, components = max(
        candidates, key=lambda item: (item[0], -item[1])
    )
    candidate_scores = tuple(
        (item[1], float(item[0])) for item in candidates
    )
    return SpeakerClusteringResult(
        labels=tuple(int(item) for item in labels),
        centroids=centroids_tuple,
        num_speakers=count,
        silhouette=score,
        selection_score=score,
        point_silhouettes=tuple(float(item) for item in components),
        candidate_scores=candidate_scores,
        estimated=True,
        method=method,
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
