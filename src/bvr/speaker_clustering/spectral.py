"""局部缩放谱嵌入与说话人数选择喵。"""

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

# `partition` 的返回形状：`(labels, centroids, silhouette, components)`。
PartitionResult = tuple[np.ndarray, tuple[np.ndarray, ...], float, np.ndarray]
# 谱 k-means 的返回形状：`(labels, silhouette, components)`。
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
    """谱模式搜索人数用的超参数集合，字段与 `cluster_speaker_embeddings` 的开关一一对应喵。"""

    max_speakers: int
    min_silhouette: float
    min_cluster_weight_ratio: float
    min_eigengap: float
    relative_eigengap_ratio: float
    max_eigengap_candidates: int
    spectral_neighbors: int


@dataclass(frozen=True)
class SpectralSearchHooks:
    """把外部依赖（嵌入、切树、谱切分、中心、重排）注入搜索流程的回调集合喵。

    这样 spectral 模块不用反向 import 包入口，避免循环依赖。
    """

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
    """对已归一化的 embedding 构建局部缩放 kNN 亲和图，返回归一化拉普拉斯最小的若干特征对喵。

    结果按特征值降序排列为 `(eigenvalues, eigenvectors)`，特征向量数最多 `max_speakers + 1` 个。
    """
    sample_count = len(matrix)
    # 样本只有 32～50 个时，固定 30 邻居的图几乎是全连接，会把除 K=1 以外的特征间隙全抹平。
    # 所以邻居数随样本量缩放，同时留够邻居让每个真实说话人簇能连起来。
    neighbor_count = min(neighbors, max(8, sample_count // 6), sample_count - 1)
    normalized = matrix.astype(np.float64, copy=False)
    neighbor_indices = np.empty((sample_count, neighbor_count), dtype=np.int64)
    neighbor_similarities = np.empty((sample_count, neighbor_count), dtype=np.float64)
    # 按 256 行分块算相似度矩阵，样本上万时也不会一次性撑爆内存。
    block_size = 256
    for start in range(0, sample_count, block_size):
        end = min(sample_count, start + block_size)
        block = normalized[start:end] @ normalized.T
        # 对角线（自身）设为 -inf，避免把自己选进 kNN 邻居。
        for row in range(end - start):
            block[row, start + row] = -np.inf
        indices = np.argpartition(-block, neighbor_count - 1, axis=1)[
            :, :neighbor_count
        ]
        neighbor_indices[start:end] = indices
        neighbor_similarities[start:end] = np.take_along_axis(block, indices, axis=1)

    # 下面把 kNN 相似度转成带局部缩放的高斯核亲和度：sigma_i 取第 i 个点到其第 k 近邻的距离。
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
    # 稀疏有向 kNN 图取 `max(A, A^T)` 对称化，再清掉自环与零元素。
    affinity = affinity.maximum(affinity.T)
    affinity.setdiag(0.0)
    affinity.eliminate_zeros()
    degree = np.asarray(affinity.sum(axis=1)).ravel()
    # 归一化拉普拉斯用对称形式 `D^-1/2 W D^-1/2`，下面直接对它求最大特征值。
    inverse_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    normalized_affinity = diags(inverse_sqrt) @ affinity @ diags(inverse_sqrt)
    # 多求一个特征值用于算间隙；同时不能超过 `sample_count - 1`（eigsh 要求 k < n）。
    rank = min(max_speakers + 1, sample_count - 1)
    eigenvalues, eigenvectors = eigsh(
        normalized_affinity,
        k=rank,
        which="LA",
        # 局部图可能有一模一样的单位特征值（每个不连通说话人簇各一个）；
        # Lanczos 容差太松会提前停，重数没算全就会漏掉一个真实说话人。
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
    """在前 `count` 个谱特征向量上做多次 k-means，返回轮廓分最高的一次划分喵。

    特征向量先按行 L2 归一化；每个 `seed` 独立运行，失败或簇数凑不齐就跳过，
    全部失败时返回 `None`。
    """
    embedding = eigenvectors[:, :count]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / np.maximum(norms, 1e-12)
    best: SpectralPartitionResult | None = None
    # 固定 3 个随机种子求稳，k-means 对初始化敏感，多跑几次取最好的。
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
        # 出现空簇说明这次 k-means 退化了，不算有效结果。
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
    """用谱特征间隙估计人数并挑选最终聚类，返回 `SpeakerClusteringResult` 或 `None`喵。

    取特征值间隙最大的位置作为首要候选；若最大间隙落在第 1 个位置（即暗示只有 1 个说话人），
    直接返回 `None` 让调用方走兜底选择。其余间隙过阈值的位置作为额外候选（最多
    `max_eigengap_candidates` 个），在每个候选人数上同时评估 AHC 与谱 k-means 并取轮廓分高者；
    最优结果若 `>= min_silhouette` 且人数大于 2，还会尝试用更少人数以 `SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN`
    的优势翻盘；最终分数仍不够门槛则退回单说话人。
    """
    sample_count = len(matrix)
    eigenvalues, eigenvectors = hooks.embedding(
        matrix,
        config.max_speakers,
        neighbors=config.spectral_neighbors,
    )
    # 相邻特征值之差：第 i 个间隙对应“i+1 个说话人”的候选。
    gaps = eigenvalues[:-1] - eigenvalues[1:]
    top_index = int(np.argmax(gaps))
    top_gap = float(gaps[top_index])
    # 间隙门槛取绝对下限与“最大间隙的相对比例”两者中的较大值，噪声小间隙不配当候选。
    gap_cutoff = max(
        config.min_eigengap,
        config.relative_eigengap_ratio * max(0.0, top_gap),
    )
    # 只保留过门槛的候选，按间隙降序取前 `max_eigengap_candidates` 个。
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
        """对指定人数分别跑 AHC 与谱 k-means，返回更优者的 `(labels, score, components, 方法名, 各方法分数)`喵。

        占比低于 `min_cluster_weight_ratio` 的划分会被否决；两种方法都不可行时返回 `None`。
        """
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
            # 最小簇的权重占比不达标就丢弃这份候选，免得留下碎簇。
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
        # 按分数升序排序后取最大值；排序只为让 `alternative_scores` 稳定可复现。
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
    # 最大间隙在 index 0 说明谱图只支持“单人”；此时一个候选都不评，直接交还 `None`。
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
        # 只有严格超过 1e-9 才换人，分数并列时保留先出现的（间隙更大的）候选。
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
    # 低人数翻盘：人数>2 时逐个检查没进候选的较少人数，若分数差距在余量内就改判。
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
            # 必须比当前最优高出至少一个余量才算够格，打平可不算。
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
            # 方法名加后缀，方便从结果里看出这里是被低人数翻盘过的。
            best_name = f"{best_name}-lower-count-override"
            candidate_counts.add(best_count)
    # 最优划分的轮廓分仍未过门槛，就退回单人，`point_silhouettes` 统一填 -2.0 哨兵。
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
