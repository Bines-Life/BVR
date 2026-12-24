"""自适应说话人数量估计的回归测试：silhouette 模式与 spectral eigengap 模式都在这喵。"""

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
    """验证可分簇能被自动估出正确人数，质心保持单位长度。"""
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
    """验证单一说话人不会被 silhouette 的离群点骗去强行劈成多簇。"""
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
    """验证 spectral eigengap 模式同样能估出可分的说话人数量并给出摘要。"""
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
    """验证 spectral 模式在单一说话人输入下不会误拆成多簇。"""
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
    """验证样本只有 32 条时 spectral 模式的邻域仍保留，两种模式都分对两簇。"""
    rng = np.random.default_rng(42)
    # 两个方向很接近的说话人，只靠微小扰动区分，专挑邻域太小会翻车的情况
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
    """验证特征值间隙没有明显证据时，spectral 模式回退到 silhouette 链路。"""
    embeddings, _ = _synthetic_clusters(2)
    original = clustering_module._spectral_embedding

    def flat_spectrum(matrix, max_speakers, *, neighbors=30):
        """伪造一条几乎平坦的谱，让 eigengap 找不到有效候选。"""
        eigenvalues, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        # 单调递减的微小差值，保证所有 gap 都低于阈值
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
    """验证多说话人划分的 silhouette 太弱时被否决，退回单说话人。"""
    embeddings, _ = _synthetic_clusters(2)
    original = clustering_module._weighted_silhouette

    def weak_multispeaker(distance, labels, weights):
        """只要划分多于一个簇就把 silhouette 压到阈值以下。"""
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
    """验证相对最强 gap 太小的候选会被过滤，只留下真正有分量的那一个。"""
    embeddings, truth = _synthetic_clusters(4)
    original = clustering_module._spectral_embedding

    def fake_spectral(matrix, max_speakers, *, neighbors=30):
        """伪造一个第 4 个 gap 独大、其余很小的谱，测试相对比例过滤。"""
        _, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        # 第 4 个位置是 0.100，第 2 个位置只有 0.012，低于 0.15 倍上限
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
    """验证被过分割时，更少人数的更强划分会把结果覆盖回正确人数。"""
    embeddings, truth = _synthetic_clusters(4)
    original = clustering_module._spectral_embedding

    def over_split_spectrum(matrix, max_speakers, *, neighbors=30):
        """伪造一个第 6/8 位置 gap 更大、诱导过分割的谱。"""
        _, eigenvectors = original(matrix, max_speakers, neighbors=neighbors)
        # 0.200 与 0.150 的 gap 会把候选往 6、8 个簇上带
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
    """验证 kmeans 出现空簇报错后重试仍失败时返回 None，而不是直接崩掉。"""
    def fail_kmeans(*args, **kwargs):
        """模拟 scipy 的空簇异常，让所有重试都失败。"""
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
    """验证显式指定人数时跳过估计，且人数受 `max_speakers` 上限约束。"""
    embeddings, _ = _synthetic_clusters(3)

    forced = cluster_speaker_embeddings(embeddings, num_speakers=2)
    bounded = cluster_speaker_embeddings(embeddings, num_speakers=3, max_speakers=2)

    assert forced.num_speakers == 2
    assert forced.estimated is False
    assert forced.candidate_scores == ((2, forced.silhouette),)
    assert bounded.num_speakers == 2
