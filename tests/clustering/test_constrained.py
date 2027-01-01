"""带约束的聚类测试：同窗口的 cannot-link 约束、原型匹配和输入校验都在这喵。"""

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
    """验证同一窗口内的高相似向量仍被 cannot-link 强制分到不同簇。"""
    # 两个向量余弦很接近，光看相似度会被并在一起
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
    """验证跨窗口的同一说话人能被重新聚到一起，划分完全正确。"""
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
    """验证退化到 constrained-kmeans 时，同组 3 个样本依旧互不相同。"""
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(120, 64)).astype(np.float32)
    # 每 3 条属于同一个窗口组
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


def test_overfull_window_assigns_tied_rows_in_input_order() -> None:
    embeddings = np.array([[1, 0], [1, 0], [1, 0]], dtype=np.float32)

    result = cluster_constrained_speaker_embeddings(
        embeddings, groups=(0, 0, 0), max_speakers=2
    )

    # 同分时前两行依次占用空簇，最后一行才复用已有的簇。
    assert result.labels == (0, 1, 0)


def test_tiny_cluster_is_not_counted_but_main_speakers_remain() -> None:
    """验证权重极低的极小簇不计入人数，但两个主要说话人仍完整保留。"""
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
    # 最后一条是权重只有 0.01 的过渡单元，不该被当成独立说话人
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
    """验证小样本下开启复杂度惩罚会把中间的过渡单元吸收进已有簇。"""
    rng = np.random.default_rng(3)
    first = np.tile(np.array([1.0, 0.0, 0.0]), (3, 1))
    second = np.tile(np.array([0.0, 0.0, 1.0]), (2, 1))
    # 夹在两个簇正中间的桥接向量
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
    """验证原型匹配返回最佳索引、次佳索引以及相似度差值 margin；空列表返回 None。"""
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
    """验证非法输入维度、零权重和越界阈值都会抛 ValueError。"""
    with pytest.raises(ValueError, match="二维"):
        cluster_speaker_embeddings([1.0, 2.0])
    with pytest.raises(ValueError, match="weights"):
        cluster_speaker_embeddings(np.eye(2, dtype=np.float32), weights=[1.0, 0.0])
    with pytest.raises(ValueError, match="min_silhouette"):
        cluster_speaker_embeddings(np.eye(2, dtype=np.float32), min_silhouette=1.1)
