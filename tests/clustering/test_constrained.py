from __future__ import annotations

import numpy as np
import pytest

from bvr.speaker_clustering import (
    cluster_constrained_speaker_embeddings,
    cluster_speaker_embeddings,
    match_to_prototypes,
)

from .helpers import _partition_accuracy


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
    assert _partition_accuracy(np.array([0] * 30 + [1] * 30), result.labels[:-1]) > 0.97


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
        cluster_speaker_embeddings(np.eye(2, dtype=np.float32), weights=[1.0, 0.0])
    with pytest.raises(ValueError, match="min_silhouette"):
        cluster_speaker_embeddings(np.eye(2, dtype=np.float32), min_silhouette=1.1)
