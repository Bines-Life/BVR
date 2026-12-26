"""无监督说话人聚类与说话人数估计喵。

本包只吃 speaker embedding，故意不依赖声纹库：目标是把一段录音切成若干个匿名说话人，
而不是认出某个已注册的身份，杂鱼别搞混啦。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import squareform

from ..embedding import l2_normalize
from .constants import (
    CLUSTERING_COUNT_MODES,
    MIN_CENTERING_COMMON_RATIO,
    MIN_CENTERING_SAMPLES,
    SPEAKER_COUNT_MODES,
)
from .constrained import cluster_constrained_speaker_embeddings
from .matching import match_to_prototypes
from .metrics import center_embeddings as _center_embeddings
from .metrics import centroids as _centroids
from .metrics import cosine_distance as _cosine_distance
from .metrics import normalize_embeddings as _normalize_embeddings
from .metrics import partition as _partition_impl
from .metrics import remap_labels as _remap_labels
from .metrics import should_center_embeddings as _should_center_embeddings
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
    """按样本权重计算平均轮廓系数，返回 `(总分, 逐点轮廓值)` 喵。"""
    return _weighted_silhouette_impl(distance, labels, weights)


def _partition(
    matrix: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
    tree: np.ndarray,
    count: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None:
    """按给定簇数切 AHC 树并返回 `(labels, centroids, score, components)`，簇数凑不齐返回 `None`。"""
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
    """把相似度矩阵转成归一化拉普拉斯最小特征对，返回按特征值降序排列的 `(特征值, 特征向量)`。"""
    return spectral_embedding(matrix, max_speakers, neighbors=neighbors)


def _spectral_partition(
    eigenvectors: np.ndarray,
    count: int,
    distance: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """在谱嵌入向量上做 k-means，返回最佳一次运行的 `(labels, silhouette, components)`。"""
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
    """对匿名说话人 embedding 聚类并估计说话人数喵。

    会在每个候选簇数上评估全连接（complete-linkage）层次聚类，用按时长加权的
    cosine silhouette 选划分：`min_silhouette` 是判定“不止一个说话人”的证据门槛，
    `min_cluster_weight_ratio` 用来否决极小的离群簇；小样本时还会施加复杂度惩罚，
    免得短录音里零星的过渡片段把人数撑大。
    `spectral` 模式下，先用局部缩放 kNN 亲和图和归一化拉普拉斯的最大特征间隙
    估计人数，再在该人数上用加权 silhouette 比较 AHC 与谱 k-means 两种划分并留更干净的那个；
    如果图给不出可用的多说话人间隙，就退回按时长加权 silhouette 选代表，
    而不是硬凑成单人。`num_speakers` 为正数时跳过模型选择，直接强制该人数。
    样本数达到 `MIN_CENTERING_SAMPLES` 且平均向量明显强于各向同性噪声
    （`MIN_CENTERING_COMMON_RATIO`）时，人数仍由原始空间决定，最终划分改用去掉公共均值
    方向后的 embedding 重新计算；只有中心化划分在该空间里的加权轮廓分确实更高、且簇占比
    仍满足 `min_cluster_weight_ratio` 时才会替换原始划分。原始空间判成单人时，允许
    中心化空间尝试恢复被公共方向压住的第二个说话人。返回的 centroids 始终留在原始
    embedding 空间，方便下游按原模型阈值继续匹配。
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
    # `-1` 是“让算法自己猜人数”的哨兵值，其余非正数或 0 都算非法输入。
    known_count = int(num_speakers)
    if known_count != -1 and known_count < 1:
        raise ValueError("num_speakers must be -1 or positive")

    matrix, weight_vector = _normalize_embeddings(embeddings, weights)
    raw_matrix = matrix
    use_centering = len(matrix) >= MIN_CENTERING_SAMPLES and _should_center_embeddings(
        matrix, min_ratio=MIN_CENTERING_COMMON_RATIO
    )

    def run(space: np.ndarray, count: int) -> SpeakerClusteringResult:
        """在指定空间中执行一次聚类，复用同一套已验证参数喵。"""
        return _cluster_normalized_embeddings(
            space,
            weight_vector,
            known_count=count,
            max_speakers=max_speakers,
            min_silhouette=min_silhouette,
            min_cluster_weight_ratio=min_cluster_weight_ratio,
            complexity_penalty=complexity_penalty,
            count_mode=count_mode,
            min_eigengap=min_eigengap,
            relative_eigengap_ratio=relative_eigengap_ratio,
            max_eigengap_candidates=max_eigengap_candidates,
            spectral_neighbors=spectral_neighbors,
            complete_linkage=complete_linkage,
        )

    result = run(raw_matrix, known_count)
    if result.num_speakers == 0:
        return result
    if use_centering:
        centered_matrix, _ = _center_embeddings(raw_matrix)
        if known_count == -1 and result.num_speakers == 1:
            # 原始空间只看到一个人时，才让中心化空间尝试恢复被公共方向压住的第二个人。
            candidate = run(centered_matrix, -1)
            if candidate.num_speakers > 1:
                result = replace(candidate, method=f"{candidate.method}+centered")
        else:
            # 人数继续由原始空间决定，避免去均值后轮廓分整体抬高导致多拆一人。
            result = _adopt_centered_partition(
                result,
                centered_matrix=centered_matrix,
                weight_vector=weight_vector,
                centered_result=run(centered_matrix, result.num_speakers),
                min_cluster_weight_ratio=min_cluster_weight_ratio,
            )
    labels = np.asarray(result.labels, dtype=np.int64)
    return replace(
        result,
        centroids=_centroids(
            raw_matrix, labels, weight_vector, result.num_speakers
        ),
    )


def _adopt_centered_partition(
    raw_result: SpeakerClusteringResult,
    *,
    centered_matrix: np.ndarray,
    weight_vector: np.ndarray,
    centered_result: SpeakerClusteringResult,
    min_cluster_weight_ratio: float,
) -> SpeakerClusteringResult:
    """人数沿用原始空间，只在中心化划分确实更干净且簇占比合法时替换最终标签喵。

    比较统一在中心化空间做：先算原始划分在该空间里的加权轮廓分，再和同人数的
    中心化划分比较，避免把两种距离空间下不可比的分数直接放在一起。
    """
    if centered_result.num_speakers != raw_result.num_speakers:
        return raw_result
    total_weight = float(np.sum(weight_vector))
    if total_weight <= 0.0:
        return raw_result
    centered_labels = np.asarray(centered_result.labels, dtype=np.int64)
    centered_totals = [
        float(np.sum(weight_vector[centered_labels == label]))
        for label in range(centered_result.num_speakers)
    ]
    if min(centered_totals) / total_weight < min_cluster_weight_ratio:
        return raw_result
    raw_labels = np.asarray(raw_result.labels, dtype=np.int64)
    raw_centered_score, _ = _weighted_silhouette(
        _cosine_distance(centered_matrix), raw_labels, weight_vector
    )
    if centered_result.silhouette <= raw_centered_score + 1e-9:
        return raw_result
    # 人数选择摘要仍来自原始空间；只有单候选时才同步最终划分的轮廓分。
    candidate_scores = raw_result.candidate_scores
    if (
        len(candidate_scores) == 1
        and candidate_scores[0][0] == centered_result.num_speakers
    ):
        candidate_scores = (
            (centered_result.num_speakers, centered_result.selection_score),
        )
    return replace(
        raw_result,
        labels=centered_result.labels,
        silhouette=centered_result.silhouette,
        selection_score=centered_result.selection_score,
        point_silhouettes=centered_result.point_silhouettes,
        candidate_scores=candidate_scores,
        method=f"{raw_result.method}+centered",
    )


def _cluster_normalized_embeddings(
    matrix: np.ndarray,
    weight_vector: np.ndarray,
    *,
    known_count: int,
    max_speakers: int,
    min_silhouette: float,
    min_cluster_weight_ratio: float,
    complexity_penalty: float,
    count_mode: str,
    min_eigengap: float,
    relative_eigengap_ratio: float,
    max_eigengap_candidates: int,
    spectral_neighbors: int,
    complete_linkage: bool,
) -> SpeakerClusteringResult:
    """在已经归一化、按需中心化的 embedding 矩阵上执行聚类喵。"""
    sample_count = len(matrix)
    # 退化情况：没有样本，或只有一个样本，下面单独短路，不进入聚类流程。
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

    # 只有两个样本时层次聚类退化，直接按 cosine 距离、时长占比和人数上限人工判定能否拆分。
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
        # 指定了人数就跳过模型选择，但受样本数和 `max_speakers` 上限约束。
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

    # 谱模式至少要 32 个样本，图上的 kNN 结构与特征间隙才稍微靠得住。
    if count_mode == "spectral" and sample_count >= 32:
        # 给“单样本簇”留出余地，簇数最多到 `sample_count - 2`。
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

    # 兜底路径：逐个候选簇数（2..maximum）切树，用加权 silhouette 减复杂度惩罚打分。
    maximum = min(max_speakers, sample_count - 1)
    scores_by_count: dict[int, float] = {}
    best: tuple[int, np.ndarray, tuple[np.ndarray, ...], float, np.ndarray] | None = (
        None
    )
    # silhouette 理论下限是 -1，取 -2 作为“还没有任何候选”的初值。
    best_score = -2.0
    for count in range(2, maximum + 1):
        partition = _partition(matrix, distance, weight_vector, tree, count)
        if partition is None:
            continue
        labels, centroids, score, components = partition
        totals = [
            float(np.sum(weight_vector[labels == label])) for label in range(count)
        ]
        # 任何一簇的权重占比低于阈值就整组否决，防止孤立片段自成一类。
        if min(totals) / float(np.sum(weight_vector)) < min_cluster_weight_ratio:
            continue
        # 复杂度惩罚随人数线性增长、按样本数归一化，簇越多扣得越狠。
        selection_score = score - complexity_penalty * ((count - 1) / sample_count)
        scores_by_count[count] = selection_score
        if selection_score > best_score + 1e-9:
            best_score = selection_score
            best = (count, labels, centroids, score, components)
        # 分数打平时选更少的人数，别问，问就是奥卡姆剃刀喵。
        elif (
            abs(selection_score - best_score) <= 1e-9
            and best is not None
            and count < best[0]
        ):
            best = (count, labels, centroids, score, components)

    candidate_scores = sorted(scores_by_count.items())
    # 没有任何候选过线，或者最好成绩还够不到 `min_silhouette`，就老老实实退回单人。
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
