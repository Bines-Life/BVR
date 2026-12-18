"""Constrained clustering for local stems from overlapping windows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..embedding import l2_normalize
from .constants import CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES
from .metrics import centroids as compute_centroids
from .metrics import (
    cosine_distance,
    normalize_embeddings,
    weighted_silhouette,
)
from .types import SpeakerClusteringResult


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
    matrix, weight_vector = normalize_embeddings(embeddings, weights)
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

    distance = cosine_distance(matrix)
    cluster_centroids = [l2_normalize(row) for row in matrix]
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
            tuple(cluster_centroids[index] for index in active),
        )

    if sample_count <= CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES:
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
                        np.dot(cluster_centroids[left], cluster_centroids[right])
                    )
                    if similarity > best_similarity + 1e-12 or (
                        abs(similarity - best_similarity) <= 1e-12
                        and best_pair is not None
                        and (left, right) < best_pair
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
            cluster_centroids[left] = l2_normalize(aggregated.astype(np.float32))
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
        global_direction = l2_normalize(np.mean(matrix, axis=0).astype(np.float32))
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
                        order = np.argsort(-np.max(similarities, axis=1), kind="stable")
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
                                cluster = int(np.argmax(similarities[row]))
                            labels[indices[row]] = cluster
                for cluster in range(count):
                    mask = labels == cluster
                    if np.any(mask):
                        aggregated = np.sum(
                            matrix[mask].astype(np.float64) * weight_vector[mask, None],
                            axis=0,
                        )
                        center_matrix[cluster] = l2_normalize(
                            aggregated.astype(np.float32)
                        )
                    else:
                        similarities = np.max(matrix @ center_matrix.T, axis=1)
                        center_matrix[cluster] = matrix[int(np.argmin(similarities))]
                if np.array_equal(previous, labels):
                    break
            if len(np.unique(labels)) != count:
                continue
            snapshots[count] = (
                labels,
                compute_centroids(matrix, labels, weight_vector, count),
            )

    if not snapshots:
        labels = np.zeros(sample_count, dtype=np.int64)
        centroids_tuple = compute_centroids(matrix, labels, weight_vector, 1)
        score, components = weighted_silhouette(distance, labels, weight_vector)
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
        score, components = weighted_silhouette(distance, labels, weight_vector)
        candidates.append((score, count, labels, centroids_tuple, components))
    score, count, labels, centroids_tuple, components = max(
        candidates, key=lambda item: (item[0], -item[1])
    )
    candidate_scores = tuple((item[1], float(item[0])) for item in candidates)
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
