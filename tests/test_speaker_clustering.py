from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
from scipy.cluster.vq import ClusterError

import bvr.speaker_clustering as clustering_module
from bvr.speaker_clustering import (
    cluster_constrained_speaker_embeddings,
    cluster_speaker_embeddings,
    match_to_prototypes,
)


def _partition_accuracy(truth: np.ndarray, predicted: tuple[int, ...]) -> float:
    pred = np.asarray(predicted)
    truth_labels = sorted(set(truth.tolist()))
    pred_labels = sorted(set(pred.tolist()))
    if len(truth_labels) != len(pred_labels):
        return 0.0
    best = 0.0
    for assignment in permutations(pred_labels):
        mapping = dict(zip(truth_labels, assignment))
        mapped = np.asarray([mapping[item] for item in truth])
        best = max(best, float(np.mean(mapped == pred)))
    return best


def _synthetic_clusters(
    speakers: int, *, samples: int = 72, noise: float = 0.06
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261216 + speakers)
    centers = rng.normal(size=(speakers, 64))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    truth = np.arange(samples) % speakers
    rng.shuffle(truth)
    matrix = centers[truth] + rng.normal(scale=noise, size=(samples, 64))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float32), truth


@pytest.mark.parametrize("speaker_count", [2, 3, 4, 5])
def test_adaptive_clustering_estimates_separable_speaker_count(
    speaker_count: int,
) -> None:
    embeddings, truth = _synthetic_clusters(speaker_count)

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=6,
        min_silhouette=0.10,
    )

    assert result.estimated is True
    assert result.num_speakers == speaker_count
    assert result.silhouette > 0.5
    assert _partition_accuracy(truth, result.labels) > 0.97
    assert len(result.centroids) == speaker_count
    assert all(
        np.linalg.norm(centroid) == pytest.approx(1.0, abs=1e-5)
        for centroid in result.centroids
    )


def test_single_speaker_is_not_over_split_by_silhouette_outliers() -> None:
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(48, 64)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    result = cluster_speaker_embeddings(embeddings, max_speakers=5)

    assert result.num_speakers == 1
    assert result.labels == (0,) * len(embeddings)
    assert result.point_silhouettes == (-2.0,) * len(embeddings)
    assert result.silhouette == 0.0


@pytest.mark.parametrize("speaker_count", [2, 3, 4, 5])
def test_spectral_eigengap_mode_estimates_separable_speaker_count(
    speaker_count: int,
) -> None:
    embeddings, truth = _synthetic_clusters(speaker_count)

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=6,
        count_mode="spectral",
        min_eigengap=0.02,
    )

    assert result.num_speakers == speaker_count
    assert result.method.startswith("spectral-eigengap")
    assert result.eigengap is not None and result.eigengap > 0.02
    assert speaker_count in result.candidate_speaker_counts
    assert _partition_accuracy(truth, result.labels) > 0.97
    assert result.summary()["eigengap"] is not None
    assert result.summary()["candidate_speaker_counts"]


def test_spectral_eigengap_mode_keeps_single_speaker_together() -> None:
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(48, 64)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=5,
        count_mode="spectral",
        min_eigengap=0.02,
    )

    assert result.num_speakers == 1
    assert len(set(result.labels)) == 1


def test_spectral_mode_keeps_local_neighbourhood_for_32_embeddings() -> None:
    rng = np.random.default_rng(42)
    first = np.array([1.0, 0.0] + [0.0] * 62)
    second = np.array([0.8, 0.6] + [0.0] * 62)
    embeddings = np.vstack(
        [
            first + rng.normal(scale=0.01, size=(16, 64)),
            second + rng.normal(scale=0.01, size=(16, 64)),
        ]
    ).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    spectral = cluster_speaker_embeddings(
        embeddings,
        max_speakers=5,
        count_mode="spectral",
        min_eigengap=0.01,
    )
    silhouette = cluster_speaker_embeddings(
        embeddings,
        max_speakers=5,
        count_mode="silhouette",
    )

    assert silhouette.num_speakers == 2
    assert silhouette.silhouette > 0.9
    assert spectral.num_speakers == 2
    assert spectral.method.startswith("spectral-eigengap")


def test_spectral_mode_falls_back_to_silhouette_without_gap_evidence(
    monkeypatch,
) -> None:
    embeddings, _ = _synthetic_clusters(2)
    original = clustering_module._spectral_embedding

    def flat_spectrum(matrix, max_speakers, *, neighbors=30):
        eigenvalues, eigenvectors = original(
            matrix, max_speakers, neighbors=neighbors
        )
        weak = np.linspace(0.001, 0.0001, len(eigenvalues) - 1)
        return 1.0 - np.concatenate(([0.0], np.cumsum(weak))), eigenvectors

    monkeypatch.setattr(
        clustering_module, "_spectral_embedding", flat_spectrum
    )

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=5,
        count_mode="spectral",
        min_eigengap=0.02,
    )

    assert result.num_speakers == 2
    assert result.method == "complete-linkage+silhouette"


def test_spectral_mode_rejects_weak_multispeaker_partition(
    monkeypatch,
) -> None:
    embeddings, _ = _synthetic_clusters(2)
    original = clustering_module._weighted_silhouette

    def weak_multispeaker(distance, labels, weights):
        score, components = original(distance, labels, weights)
        if len(set(np.asarray(labels).tolist())) > 1:
            return 0.04, components
        return score, components

    monkeypatch.setattr(
        clustering_module, "_weighted_silhouette", weak_multispeaker
    )

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=5,
        count_mode="spectral",
        min_silhouette=0.10,
    )

    assert result.num_speakers == 1
    assert result.labels == (0,) * len(embeddings)
    assert result.method == "spectral-eigengap+single-speaker-fallback"


def test_spectral_candidates_filter_low_gaps_relative_to_strongest(
    monkeypatch,
) -> None:
    embeddings, truth = _synthetic_clusters(4)
    original = clustering_module._spectral_embedding

    def fake_spectral(matrix, max_speakers, *, neighbors=30):
        _, eigenvectors = original(
            matrix, max_speakers, neighbors=neighbors
        )
        gaps = np.array(
            [0.001, 0.012, 0.001, 0.100, 0.005, 0.003, 0.002, 0.001],
            dtype=np.float64,
        )[:max_speakers]
        eigenvalues = np.concatenate(([1.0], 1.0 - np.cumsum(gaps)))
        return eigenvalues, eigenvectors

    monkeypatch.setattr(
        clustering_module, "_spectral_embedding", fake_spectral
    )

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=8,
        count_mode="spectral",
        min_eigengap=0.01,
        relative_eigengap_ratio=0.15,
        max_eigengap_candidates=3,
    )

    assert result.num_speakers == 4
    assert 4 in result.candidate_speaker_counts
    assert 2 not in result.candidate_speaker_counts
    assert _partition_accuracy(truth, result.labels) > 0.97


def test_spectral_mode_overrides_over_split_with_stronger_lower_count(
    monkeypatch,
) -> None:
    embeddings, truth = _synthetic_clusters(4)
    original = clustering_module._spectral_embedding

    def over_split_spectrum(matrix, max_speakers, *, neighbors=30):
        _, eigenvectors = original(
            matrix, max_speakers, neighbors=neighbors
        )
        gaps = np.array(
            [0.001, 0.001, 0.001, 0.001, 0.001, 0.200, 0.001, 0.150],
            dtype=np.float64,
        )[:max_speakers]
        eigenvalues = np.concatenate(([1.0], 1.0 - np.cumsum(gaps)))
        return eigenvalues, eigenvectors

    monkeypatch.setattr(
        clustering_module, "_spectral_embedding", over_split_spectrum
    )

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=8,
        count_mode="spectral",
        min_eigengap=0.01,
        min_cluster_weight_ratio=0.03,
        max_eigengap_candidates=2,
    )

    assert result.num_speakers == 4
    assert result.method == (
        "spectral-eigengap+ahc-lower-count-override"
    )
    assert result.silhouette > 0.7
    assert result.eigengap == pytest.approx(0.001)
    assert result.candidate_speaker_counts == (4, 6, 8)
    assert _partition_accuracy(truth, result.labels) > 0.97


def test_spectral_partition_retries_after_empty_kmeans_cluster(
    monkeypatch,
) -> None:
    def fail_kmeans(*args, **kwargs):
        raise ClusterError("empty cluster")

    monkeypatch.setattr(clustering_module, "kmeans2", fail_kmeans)

    result = clustering_module._spectral_partition(
        np.eye(4, 3, dtype=np.float64),
        2,
        np.zeros((4, 4), dtype=np.float64),
        np.ones(4, dtype=np.float64),
    )

    assert result is None


def test_known_speaker_count_bypasses_estimation_and_is_bounded() -> None:
    embeddings, _ = _synthetic_clusters(3)

    forced = cluster_speaker_embeddings(embeddings, num_speakers=2)
    bounded = cluster_speaker_embeddings(
        embeddings, num_speakers=3, max_speakers=2
    )

    assert forced.num_speakers == 2
    assert forced.estimated is False
    assert forced.candidate_scores == ((2, forced.silhouette),)
    assert bounded.num_speakers == 2


def test_constrained_clustering_respects_same_window_cannot_link() -> None:
    left = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    close = np.array([0.95, 0.31, 0.0], dtype=np.float32)
    embeddings = np.stack([left, close, left, close])

    result = cluster_constrained_speaker_embeddings(
        embeddings,
        groups=(0, 0, 1, 1),
        max_speakers=4,
    )

    assert result.num_speakers == 2
    assert result.labels[0] != result.labels[1]
    assert result.labels[0] == result.labels[2]
    assert result.labels[1] == result.labels[3]
    assert result.method == "constrained-agglomerative+silhouette"


def test_constrained_clustering_recovers_speakers_across_windows() -> None:
    speakers = np.eye(3, dtype=np.float32)
    embeddings = np.stack(
        [
            speakers[0],
            speakers[1],
            speakers[1],
            speakers[2],
            speakers[0],
            speakers[2],
        ]
    )
    truth = np.array([0, 1, 1, 2, 0, 2])

    result = cluster_constrained_speaker_embeddings(
        embeddings,
        groups=(0, 0, 1, 1, 2, 2),
        max_speakers=4,
    )

    assert result.num_speakers == 3
    assert _partition_accuracy(truth, result.labels) == 1.0


def test_constrained_clustering_falls_back_without_violating_groups() -> None:
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(120, 64)).astype(np.float32)
    groups = [index // 3 for index in range(120)]

    result = cluster_constrained_speaker_embeddings(
        embeddings,
        groups,
        max_speakers=8,
    )

    assert 2 <= result.num_speakers <= 8
    assert result.method == "constrained-kmeans+silhouette"
    for start in range(0, 120, 3):
        assert len(set(result.labels[start : start + 3])) == 3


def test_tiny_cluster_is_not_counted_but_main_speakers_remain() -> None:
    rng = np.random.default_rng(10)
    matrix = np.vstack(
        [
            np.tile(np.array([1.0, 0.0, 0.0]), (30, 1)),
            np.tile(np.array([0.0, 1.0, 0.0]), (30, 1)),
            np.array([[0.0, 0.0, 1.0]]),
        ]
    ).astype(np.float32)
    matrix += rng.normal(scale=0.02, size=matrix.shape).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    weights = [1.0] * 60 + [0.01]

    result = cluster_speaker_embeddings(
        matrix,
        weights=weights,
        max_speakers=4,
        min_cluster_weight_ratio=0.05,
    )

    assert result.num_speakers == 2
    assert result.labels[-1] in {0, 1}
    assert _partition_accuracy(
        np.array([0] * 30 + [1] * 30), result.labels[:-1]
    ) > 0.97


def test_small_sample_complexity_penalty_absorbs_transition_unit() -> None:
    rng = np.random.default_rng(3)
    first = np.tile(np.array([1.0, 0.0, 0.0]), (3, 1))
    second = np.tile(np.array([0.0, 0.0, 1.0]), (2, 1))
    bridge = np.array([[0.5, 0.0, 0.5]])
    embeddings = np.vstack([first, second, bridge]).astype(np.float32)
    embeddings[:, 1] += rng.normal(scale=0.01, size=len(embeddings))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    unpenalized = cluster_speaker_embeddings(
        embeddings,
        max_speakers=4,
        complexity_penalty=0.0,
    )
    penalized = cluster_speaker_embeddings(
        embeddings,
        max_speakers=4,
        complexity_penalty=0.75,
    )

    assert unpenalized.num_speakers == 3
    assert penalized.num_speakers == 2
    assert penalized.selection_score < penalized.silhouette
    assert penalized.labels[-1] in {0, 1}


def test_prototype_match_returns_similarity_and_runner_up_margin() -> None:
    target = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    rival = np.array([0.8, 0.6, 0.0], dtype=np.float32)

    match = match_to_prototypes(
        np.array([0.95, 0.05, 0.0], dtype=np.float32), [rival, target]
    )

    assert match is not None
    assert match.index == 1
    assert match.competitor_index == 0
    assert match.similarity == pytest.approx(0.996, abs=0.01)
    assert match.competitor_similarity is not None
    assert match.margin is not None
    assert match.margin > 0.15
    assert match_to_prototypes(target, []) is None


def test_clustering_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="二维"):
        cluster_speaker_embeddings([1.0, 2.0])
    with pytest.raises(ValueError, match="weights"):
        cluster_speaker_embeddings(
            np.eye(2, dtype=np.float32), weights=[1.0, 0.0]
        )
    with pytest.raises(ValueError, match="min_silhouette"):
        cluster_speaker_embeddings(np.eye(2, dtype=np.float32), min_silhouette=1.1)
