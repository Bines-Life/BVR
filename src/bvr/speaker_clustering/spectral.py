"""Local-scaling spectral embedding and speaker-count selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import ClusterError, kmeans2
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from .constants import SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN
from .metrics import SilhouetteScorer, remap_labels, weighted_silhouette
from .types import SpeakerClusteringResult

PartitionResult = tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray]
SpectralPartitionResult = tuple[np.ndarray, float, np.ndarray]
PartitionFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
    PartitionResult | None,
]
SpectralPartitionFn = Callable[
    [np.ndarray, int, np.ndarray, np.ndarray],
    SpectralPartitionResult | None,
]
CentroidsFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, int], tuple[np.ndarray, ...]
]
RemapLabelsFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SpectralSearchConfig:
    max_speakers: int
    min_silhouette: float
    min_cluster_weight_ratio: float
    min_eigengap: float
    relative_eigengap_ratio: float
    max_eigengap_candidates: int
    spectral_neighbors: int


@dataclass(frozen=True)
class SpectralSearchHooks:
    embedding: Callable[..., tuple[np.ndarray, np.ndarray]]
    partition: PartitionFn
    spectral_partition: SpectralPartitionFn
    centroids: CentroidsFn
    remap_labels: RemapLabelsFn


def spectral_embedding(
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
    neighbor_count = min(neighbors, max(8, sample_count // 6), sample_count - 1)
    normalized = matrix.astype(np.float64, copy=False)
    neighbor_indices = np.empty((sample_count, neighbor_count), dtype=np.int64)
    neighbor_similarities = np.empty((sample_count, neighbor_count), dtype=np.float64)
    block_size = 256
    for start in range(0, sample_count, block_size):
        end = min(sample_count, start + block_size)
        block = normalized[start:end] @ normalized.T
        for row in range(end - start):
            block[row, start + row] = -np.inf
        indices = np.argpartition(-block, neighbor_count - 1, axis=1)[
            :, :neighbor_count
        ]
        neighbor_indices[start:end] = indices
        neighbor_similarities[start:end] = np.take_along_axis(block, indices, axis=1)

    rows = np.repeat(np.arange(sample_count), neighbor_count)
    columns = neighbor_indices.ravel()
    similarities = np.clip(neighbor_similarities.ravel(), -1.0, 1.0)
    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    scales = np.maximum(
        distances.reshape(sample_count, neighbor_count).max(axis=1),
        1e-3,
    )
    affinity_values = np.exp(
        -(distances * distances) / (scales[rows] * scales[columns] + 1e-12)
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
    normalized_affinity = diags(inverse_sqrt) @ affinity @ diags(inverse_sqrt)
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


def spectral_partition(
    eigenvectors: np.ndarray,
    count: int,
    distance: np.ndarray,
    weights: np.ndarray,
    *,
    kmeans_fn: Callable[..., tuple[np.ndarray, np.ndarray]] = kmeans2,
    silhouette_scorer: SilhouetteScorer = weighted_silhouette,
) -> SpectralPartitionResult | None:
    embedding = eigenvectors[:, :count]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / np.maximum(norms, 1e-12)
    best: SpectralPartitionResult | None = None
    for seed in (0, 1, 2):
        raw_labels: np.ndarray | None
        try:
            _, raw_labels = kmeans_fn(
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
        labels = remap_labels(np.asarray(raw_labels, dtype=np.int64))
        if len(np.unique(labels)) != count:
            continue
        score, components = silhouette_scorer(distance, labels, weights)
        if best is None or score > best[1]:
            best = (labels, score, components)
    return best


def select_spectral_result(
    matrix: np.ndarray,
    distance: np.ndarray,
    weight_vector: np.ndarray,
    tree: np.ndarray,
    config: SpectralSearchConfig,
    hooks: SpectralSearchHooks,
) -> SpeakerClusteringResult | None:
    sample_count = len(matrix)
    eigenvalues, eigenvectors = hooks.embedding(
        matrix,
        config.max_speakers,
        neighbors=config.spectral_neighbors,
    )
    gaps = eigenvalues[:-1] - eigenvalues[1:]
    top_index = int(np.argmax(gaps))
    top_gap = float(gaps[top_index])
    gap_cutoff = max(
        config.min_eigengap,
        config.relative_eigengap_ratio * max(0.0, top_gap),
    )
    eligible = sorted(
        (
            (float(gaps[count - 1]), count)
            for count in range(2, config.max_speakers + 1)
            if float(gaps[count - 1]) >= gap_cutoff
        ),
        reverse=True,
    )[: config.max_eigengap_candidates]
    eligible_counts = {count for _, count in eligible}

    def evaluate_count(
        candidate_count: int,
    ) -> (
        tuple[
            np.ndarray,
            float,
            np.ndarray,
            str,
            tuple[tuple[str, float], ...],
        ]
        | None
    ):
        alternatives: dict[str, tuple[np.ndarray, float, np.ndarray]] = {}
        ahc_partition = hooks.partition(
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
                >= config.min_cluster_weight_ratio
            ):
                alternatives["ahc"] = (ahc_labels, ahc_score, ahc_components)
        spectral_choice = hooks.spectral_partition(
            eigenvectors, candidate_count, distance, weight_vector
        )
        if spectral_choice is not None:
            spectral_labels, spectral_score, spectral_components = spectral_choice
            spectral_totals = [
                float(np.sum(weight_vector[spectral_labels == label]))
                for label in range(candidate_count)
            ]
            if (
                min(spectral_totals) / float(np.sum(weight_vector))
                >= config.min_cluster_weight_ratio
            ):
                alternatives["spectral"] = (
                    spectral_labels,
                    spectral_score,
                    spectral_components,
                )
        if not alternatives:
            return None
        alternatives_list = sorted(alternatives.items(), key=lambda item: item[1][1])
        method_name, chosen_partition = max(
            alternatives_list, key=lambda item: item[1][1]
        )
        partition_labels, partition_score, partition_components = chosen_partition
        alternative_scores = tuple(
            (name, float(values[1])) for name, values in alternatives_list
        )
        return (
            partition_labels,
            float(partition_score),
            partition_components,
            method_name,
            alternative_scores,
        )

    best_choice: (
        tuple[
            float,
            int,
            str,
            np.ndarray,
            np.ndarray,
            float,
            tuple[tuple[str, float], ...],
        ]
        | None
    ) = None
    for gap_value, candidate_count in eligible if top_index != 0 else ():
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
    if best_choice is None:
        return None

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
    if best_score >= config.min_silhouette and best_count > 2:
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
                < best_score + SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN - 1e-9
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
    if best_score < config.min_silhouette:
        labels = np.zeros(sample_count, dtype=np.int64)
        centroid_tuple = hooks.centroids(matrix, labels, weight_vector, 1)
        return SpeakerClusteringResult(
            labels=tuple(int(item) for item in labels),
            centroids=centroid_tuple,
            num_speakers=1,
            silhouette=0.0,
            selection_score=0.0,
            point_silhouettes=tuple(-2.0 for _ in range(sample_count)),
            candidate_scores=((best_count, best_score),),
            estimated=True,
            method="spectral-eigengap+single-speaker-fallback",
            eigengap=selected_gap,
            alternative_scores=best_alternatives,
            candidate_speaker_counts=tuple(sorted(candidate_counts)),
        )
    labels = hooks.remap_labels(best_labels)
    centroid_tuple = hooks.centroids(matrix, labels, weight_vector, best_count)
    return SpeakerClusteringResult(
        labels=tuple(int(item) for item in labels),
        centroids=centroid_tuple,
        num_speakers=best_count,
        silhouette=best_score,
        selection_score=best_score,
        point_silhouettes=tuple(float(item) for item in best_components),
        candidate_scores=((best_count, best_score),),
        estimated=True,
        method=f"spectral-eigengap+{best_name}",
        eigengap=selected_gap,
        alternative_scores=best_alternatives,
        candidate_speaker_counts=tuple(sorted(candidate_counts)),
    )
