from __future__ import annotations

import numpy as np
import pytest
from scipy.cluster.vq import ClusterError

import bvr.speaker_clustering as clustering_module
from bvr.speaker_clustering import (
    cluster_speaker_embeddings,
)

from .helpers import _partition_accuracy, _synthetic_clusters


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
        eigenvalues, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        weak = np.linspace(0.001, 0.0001, len(eigenvalues) - 1)
        return 1.0 - np.concatenate(([0.0], np.cumsum(weak))), eigenvectors

    monkeypatch.setattr(clustering_module, "_spectral_embedding", flat_spectrum)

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

    monkeypatch.setattr(clustering_module, "_weighted_silhouette", weak_multispeaker)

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
        _, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        gaps = np.array(
            [0.001, 0.012, 0.001, 0.100, 0.005, 0.003, 0.002, 0.001],
            dtype=np.float64,
        )[:max_speakers]
        eigenvalues = np.concatenate(([1.0], 1.0 - np.cumsum(gaps)))
        return eigenvalues, eigenvectors

    monkeypatch.setattr(clustering_module, "_spectral_embedding", fake_spectral)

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
        _, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        gaps = np.array(
            [0.001, 0.001, 0.001, 0.001, 0.001, 0.200, 0.001, 0.150],
            dtype=np.float64,
        )[:max_speakers]
        eigenvalues = np.concatenate(([1.0], 1.0 - np.cumsum(gaps)))
        return eigenvalues, eigenvectors

    monkeypatch.setattr(clustering_module, "_spectral_embedding", over_split_spectrum)

    result = cluster_speaker_embeddings(
        embeddings,
        max_speakers=8,
        count_mode="spectral",
        min_eigengap=0.01,
        min_cluster_weight_ratio=0.03,
        max_eigengap_candidates=2,
    )

    assert result.num_speakers == 4
    assert result.method == ("spectral-eigengap+ahc-lower-count-override")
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
    bounded = cluster_speaker_embeddings(embeddings, num_speakers=3, max_speakers=2)

    assert forced.num_speakers == 2
    assert forced.estimated is False
    assert forced.candidate_scores == ((2, forced.silhouette),)
    assert bounded.num_speakers == 2
