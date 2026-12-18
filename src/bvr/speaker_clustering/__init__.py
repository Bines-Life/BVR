"""Unsupervised speaker clustering and speaker-count estimation.

The package operates on speaker embeddings only. It deliberately has no
dependency on the voiceprint gallery: the goal is to partition one recording
into distinct anonymous speakers, not to recognize enrolled identities.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import squareform

from ..embedding import l2_normalize
from .constants import (
    CLUSTERING_COUNT_MODES,
    SPEAKER_COUNT_MODES,
)
from .constrained import cluster_constrained_speaker_embeddings
from .matching import match_to_prototypes
from .metrics import centroids as _centroids
from .metrics import cosine_distance as _cosine_distance
from .metrics import normalize_embeddings as _normalize_embeddings
from .metrics import partition as _partition_impl
from .metrics import remap_labels as _remap_labels
from .metrics import weighted_silhouette as _weighted_silhouette_impl
from .spectral import (
    SpectralSearchConfig,
    SpectralSearchHooks,
    select_spectral_result,
    spectral_embedding,
    spectral_partition,
)
from .types import PrototypeMatch, SpeakerClusteringResult

__all__ = [
    "CLUSTERING_COUNT_MODES",
    "SPEAKER_COUNT_MODES",
    "PrototypeMatch",
    "SpeakerClusteringResult",
    "cluster_constrained_speaker_embeddings",
    "cluster_speaker_embeddings",
    "match_to_prototypes",
]


def _weighted_silhouette(
    distance: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray]:
    return _weighted_silhouette_impl(distance, labels, weights)


def _partition(
    matrix: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
    tree: np.ndarray,
    count: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None:
    return _partition_impl(
        matrix,
        distance,
        weights,
        tree,
        count,
        silhouette_scorer=_weighted_silhouette,
    )


def _spectral_embedding(
    matrix: np.ndarray,
    max_speakers: int,
    *,
    neighbors: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    return spectral_embedding(matrix, max_speakers, neighbors=neighbors)


def _spectral_partition(
    eigenvectors: np.ndarray,
    count: int,
    distance: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    return spectral_partition(
        eigenvectors,
        count,
        distance,
        weights,
        kmeans_fn=kmeans2,
        silhouette_scorer=_weighted_silhouette,
    )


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
            spectral_result = select_spectral_result(
                matrix,
                distance,
                weight_vector,
                tree,
                SpectralSearchConfig(
                    max_speakers=max_count,
                    min_silhouette=min_silhouette,
                    min_cluster_weight_ratio=min_cluster_weight_ratio,
                    min_eigengap=min_eigengap,
                    relative_eigengap_ratio=relative_eigengap_ratio,
                    max_eigengap_candidates=max_eigengap_candidates,
                    spectral_neighbors=spectral_neighbors,
                ),
                SpectralSearchHooks(
                    embedding=_spectral_embedding,
                    partition=_partition,
                    spectral_partition=_spectral_partition,
                    centroids=_centroids,
                    remap_labels=_remap_labels,
                ),
            )
            if spectral_result is not None:
                return spectral_result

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
