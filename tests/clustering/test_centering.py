"""声纹公共方向去除与原型中心化排序的回归测试喵。"""

from __future__ import annotations

import numpy as np
import pytest

import bvr.speaker_clustering as clustering_module
from bvr.speaker_clustering import cluster_speaker_embeddings, match_to_prototypes
from bvr.speaker_clustering.metrics import (
    center_embeddings,
    should_center_embeddings,
)
from bvr.speaker_clustering.types import SpeakerClusteringResult


def _shared_direction_matrix() -> np.ndarray:
    """造两簇共享强公共方向、个体差异很小的单位声纹喵。"""
    rng = np.random.default_rng(11)
    common = np.zeros(32)
    common[0] = 1.0
    direction = np.zeros(32)
    direction[1] = 1.0
    first = common + 0.35 * direction + rng.normal(scale=0.01, size=(8, 32))
    second = common - 0.35 * direction + rng.normal(scale=0.01, size=(8, 32))
    matrix = np.vstack([first, second]).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_centering_suppresses_shared_direction_and_keeps_within_similarity() -> None:
    """公共方向被移除后，跨簇余弦应显著下降而簇内仍保持高相似度喵。"""
    matrix = _shared_direction_matrix()
    centered, _ = center_embeddings(matrix)

    assert should_center_embeddings(matrix, min_ratio=2.5) is True
    assert float(np.mean(matrix[:8] @ matrix[8:].T)) > 0.7
    assert float(np.mean(centered[:8] @ centered[8:].T)) < 0.0
    assert float(np.mean(centered[:8] @ centered[:8].T)) > 0.95
    assert float(np.linalg.norm(centered.mean(axis=0))) < 0.05


def test_random_unit_embeddings_are_not_treated_as_shared_direction() -> None:
    """各向同性随机单位向量不应被误判为存在公共方向喵。"""
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(48, 64)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

    assert should_center_embeddings(matrix, min_ratio=2.5) is False


def test_cluster_centroids_remain_in_original_embedding_space() -> None:
    """中心化只改变距离计算，返回的 centroids 仍应是原空间簇均值喵。"""
    matrix = _shared_direction_matrix()
    result = cluster_speaker_embeddings(matrix, max_speakers=2, min_silhouette=0.1)

    assert result.num_speakers == 2
    labels = np.asarray(result.labels)
    for index, centroid in enumerate(result.centroids):
        expected = matrix[labels == index].astype(np.float64).mean(axis=0)
        expected /= np.linalg.norm(expected)
        assert centroid == pytest.approx(expected.astype(np.float32), abs=1e-5)


def test_centered_repartition_preserves_raw_speaker_count(monkeypatch) -> None:
    """中心化只重划原空间已选出的人数，不能因轮廓分抬高再拆一人喵。"""
    matrix = _shared_direction_matrix()
    calls: list[tuple[int, float]] = []

    def fake_cluster(matrix_arg, weights, *, known_count, **kwargs):
        calls.append((known_count, float(np.linalg.norm(matrix_arg.mean(axis=0)))))
        if known_count == -1:
            return SpeakerClusteringResult(
                labels=(0, 1) * 8,
                centroids=(np.ones(32), np.ones(32)),
                num_speakers=2,
                silhouette=0.5,
                selection_score=0.5,
                point_silhouettes=(0.5,) * 16,
                candidate_scores=((2, 0.5),),
                estimated=True,
                method="raw-count",
            )
        if known_count == 2:
            return SpeakerClusteringResult(
                labels=(0,) * 8 + (1,) * 8,
                centroids=(np.ones(32), np.ones(32)),
                num_speakers=2,
                silhouette=0.6,
                selection_score=0.6,
                point_silhouettes=(0.6,) * 16,
                candidate_scores=((2, 0.6),),
                estimated=False,
                method="centered-partition",
            )
        raise AssertionError("原始空间已判出多人时，不应再让中心化空间重新估人数")

    monkeypatch.setattr(
        clustering_module, "_cluster_normalized_embeddings", fake_cluster
    )

    result = cluster_speaker_embeddings(matrix, max_speakers=3)

    assert calls[0][0] == -1
    assert calls[1][0] == 2
    assert result.num_speakers == 2
    assert result.labels == (0,) * 8 + (1,) * 8
    assert result.estimated is True
    assert result.method == "raw-count+centered"


def test_centered_repartition_rejected_when_raw_partition_is_cleaner(monkeypatch) -> None:
    """中心化划分在中心化空间里不如原划分干净时，应保留原标签喵。"""
    matrix = _shared_direction_matrix()
    raw_labels = (0,) * 8 + (1,) * 8
    worse_labels = tuple(index % 2 for index in range(16))

    def fake_cluster(matrix_arg, weights, *, known_count, **kwargs):
        if known_count == -1:
            return SpeakerClusteringResult(
                labels=raw_labels,
                centroids=(np.ones(32), np.ones(32)),
                num_speakers=2,
                silhouette=0.3,
                selection_score=0.3,
                point_silhouettes=(0.3,) * 16,
                candidate_scores=((2, 0.3),),
                estimated=True,
                method="raw-count",
            )
        return SpeakerClusteringResult(
            labels=worse_labels,
            centroids=(np.ones(32), np.ones(32)),
            num_speakers=2,
            silhouette=0.1,
            selection_score=0.1,
            point_silhouettes=(0.1,) * 16,
            candidate_scores=((2, 0.1),),
            estimated=False,
            method="centered-partition",
        )

    monkeypatch.setattr(
        clustering_module, "_cluster_normalized_embeddings", fake_cluster
    )

    result = cluster_speaker_embeddings(matrix, max_speakers=3)

    assert result.labels == raw_labels
    assert result.silhouette == 0.3
    assert result.method == "raw-count"


def test_centered_repartition_rejected_when_cluster_is_too_small(monkeypatch) -> None:
    """中心化划分若拆出低于占比门槛的碎簇，即使轮廓分更高也不能采用喵。"""
    matrix = _shared_direction_matrix()
    raw_labels = (0,) * 8 + (1,) * 8
    tiny_labels = (0,) * 15 + (1,)

    def fake_cluster(matrix_arg, weights, *, known_count, **kwargs):
        if known_count == -1:
            return SpeakerClusteringResult(
                labels=raw_labels,
                centroids=(np.ones(32), np.ones(32)),
                num_speakers=2,
                silhouette=0.3,
                selection_score=0.3,
                point_silhouettes=(0.3,) * 16,
                candidate_scores=((2, 0.3),),
                estimated=True,
                method="raw-count",
            )
        return SpeakerClusteringResult(
            labels=tiny_labels,
            centroids=(np.ones(32), np.ones(32)),
            num_speakers=2,
            silhouette=0.9,
            selection_score=0.9,
            point_silhouettes=(0.9,) * 16,
            candidate_scores=((2, 0.9),),
            estimated=False,
            method="centered-partition",
        )

    monkeypatch.setattr(
        clustering_module, "_cluster_normalized_embeddings", fake_cluster
    )

    result = cluster_speaker_embeddings(
        matrix, max_speakers=3, min_cluster_weight_ratio=0.1
    )

    assert result.labels == raw_labels
    assert result.silhouette == 0.3
    assert result.method == "raw-count"


def test_raw_single_speaker_can_be_recovered_by_centering(monkeypatch) -> None:
    """原始空间只判出单人时，中心化空间恢复出更多说话人应被采用喵。"""
    matrix = _shared_direction_matrix()
    split_labels = (0,) * 8 + (1,) * 8

    def fake_cluster(matrix_arg, weights, *, known_count, **kwargs):
        if known_count == -1 and float(np.linalg.norm(matrix_arg.mean(axis=0))) > 0.5:
            return SpeakerClusteringResult(
                labels=(0,) * 16,
                centroids=(np.ones(32),),
                num_speakers=1,
                silhouette=0.0,
                selection_score=0.0,
                point_silhouettes=(-2.0,) * 16,
                candidate_scores=(),
                estimated=True,
                method="raw-single",
            )
        return SpeakerClusteringResult(
            labels=split_labels,
            centroids=(np.ones(32), np.ones(32)),
            num_speakers=2,
            silhouette=0.7,
            selection_score=0.7,
            point_silhouettes=(0.7,) * 16,
            candidate_scores=((2, 0.7),),
            estimated=True,
            method="centered-auto",
        )

    monkeypatch.setattr(
        clustering_module, "_cluster_normalized_embeddings", fake_cluster
    )

    result = cluster_speaker_embeddings(matrix, max_speakers=3)

    assert result.num_speakers == 2
    assert result.labels == split_labels
    assert result.method == "centered-auto+centered"


def test_prototype_matching_uses_centered_ranking_with_raw_scores() -> None:
    """存在公共方向时中心化排序应选中真原型，同时保留原空间分数喵。"""
    common = np.zeros(32)
    common[0] = 1.0
    first_axis = np.zeros(32)
    first_axis[1] = 1.0
    second_axis = np.zeros(32)
    second_axis[2] = 1.0
    query = (common + 0.25 * first_axis).astype(np.float32)
    query /= np.linalg.norm(query)
    prototypes = np.stack(
        [
            common + 0.40 * first_axis + 0.10 * second_axis,
            common + 0.20 * first_axis - 0.10 * second_axis,
            common - 0.20 * first_axis + 0.05 * second_axis,
        ]
    ).astype(np.float32)
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

    raw = match_to_prototypes(query, list(prototypes), center=False)
    centered = match_to_prototypes(query, list(prototypes))

    assert raw is not None and centered is not None
    assert raw.index == 1
    assert centered.index == 0
    assert centered.similarity == pytest.approx(
        float(prototypes[0] @ query), abs=1e-6
    )
