"""重叠窗口局部分离结果的带约束聚类喵。

同一窗口里的几路 stem 必然属于不同说话人（cannot-link），这里就在合并时避开这些组合，
哼，杂鱼可别让同一个窗口的两个人被并成一起啦。
"""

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
    """对局部 stem 聚类，同时禁止同一窗口的行互相合并喵。

    用于分窗盲分离：每次局部精分离可能包含至多三个不同说话人，
    所以同一窗口的两行构成 cannot-link 约束。凝聚合并只会融合窗口集合不相交的簇，
    最后由加权 silhouette 在受约束的合并路径里挑出人数。
    返回 `SpeakerClusteringResult`；`max_speakers` 非正或 `groups` 长度不匹配会抛 `ValueError`。
    """
    if max_speakers < 1:
        raise ValueError("max_speakers must be positive")
    matrix, weight_vector = normalize_embeddings(embeddings, weights)
    group_keys = list(groups)
    if len(group_keys) != len(matrix):
        raise ValueError("groups 长度必须与 embeddings 一致")
    sample_count = len(matrix)
    method = "constrained-agglomerative+silhouette"
    # 空输入和单样本不走聚类，直接短路返回合法的退化结果。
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
    # 初始每个样本自成一簇；`cluster_centroids` 与 `members`/`group_sets` 按簇下标对齐，
    # `active` 记录仍存活的簇下标，被合并掉的簇会从里面移除。
    cluster_centroids = [l2_normalize(row) for row in matrix]
    members = [[index] for index in range(sample_count)]
    group_sets = [{group_keys[index]} for index in range(sample_count)]
    active = list(range(sample_count))
    # 记录每个候选簇数下的划分快照：簇数 -> (labels, centroids)。
    snapshots: dict[
        int,
        tuple[np.ndarray, tuple[np.ndarray, ...]],
    ] = {}

    def store_snapshot() -> None:
        """把当前簇状态存进 `snapshots` 喵；簇数在 `[2, max_speakers]` 之外就跳过。"""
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

    # 样本量可控时才做 O(n^3) 级别的受约束凝聚合并；先在初始状态存一份快照。
    if sample_count <= CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES:
        store_snapshot()
        while len(active) > 1:
            best_similarity = -2.0
            best_pair: tuple[int, int] | None = None
            for left_position in range(len(active)):
                left = active[left_position]
                for right_position in range(left_position + 1, len(active)):
                    right = active[right_position]
                    # 两个簇只要有共享窗口就违反 cannot-link，直接跳过。
                    if group_sets[left] & group_sets[right]:
                        continue
                    similarity = float(
                        np.dot(cluster_centroids[left], cluster_centroids[right])
                    )
                    # 相似度并列时按簇下标字典序取较小的一对，保证结果可复现。
                    if similarity > best_similarity + 1e-12 or (
                        abs(similarity - best_similarity) <= 1e-12
                        and best_pair is not None
                        and (left, right) < best_pair
                    ):
                        best_similarity = similarity
                        best_pair = (left, right)
            # 所有剩余簇都被约束挡住合并，提前结束。
            if best_pair is None:
                break
            left, right = best_pair
            members[left].extend(members[right])
            group_sets[left].update(group_sets[right])
            # 合并后的中心按权重加权求和再 L2 归一化，用 float64 累加减少误差。
            aggregated = np.sum(
                matrix[members[left]].astype(np.float64)
                * weight_vector[members[left], None],
                axis=0,
            )
            cluster_centroids[left] = l2_normalize(aggregated.astype(np.float32))
            active.remove(right)
            store_snapshot()

    # 样本太多（或受约束合并没产生任何候选）时，退回逐窗口“一带一”分配的 k-means 近似。
    if not snapshots:
        method = "constrained-kmeans+silhouette"
        group_rows: dict[object, list[int]] = {}
        for index, key in enumerate(group_keys):
            group_rows.setdefault(key, []).append(index)
        # 簇数至少要能装下最大的那个窗口，否则同一窗口根本放不下。
        min_count = min(
            max(1, max(len(rows) for rows in group_rows.values())),
            max_speakers,
        )
        max_count = min(max_speakers, sample_count)
        # 最远点初始化：先取与全局均值方向最相反的那个样本当第一个中心。
        global_direction = l2_normalize(np.mean(matrix, axis=0).astype(np.float32))
        first_index = int(np.argmin(matrix @ global_direction))
        for count in range(min_count, max_count + 1):
            centers = [matrix[first_index]]
            while len(centers) < count:
                center_matrix = np.stack(centers)
                best_similarities = (matrix @ center_matrix.T).max(axis=1)
                # 每次挑与现有中心最不相似的样本补进来，把中心摊开。
                centers.append(matrix[int(np.argmin(best_similarities))])
            center_matrix = np.stack(centers)
            labels = np.zeros(sample_count, dtype=np.int64)
            # 最多迭代 20 轮；分配步骤按窗口整组处理，保证同窗口不撞簇。
            for _ in range(20):
                previous = labels.copy()
                for indices in group_rows.values():
                    similarities = matrix[indices] @ center_matrix.T
                    if len(indices) <= count:
                        # 窗口行数不超过簇数时用二分图最优指派，窗口内一一对应最公平。
                        rows, columns = linear_sum_assignment(-similarities)
                        for row, column in zip(rows, columns):
                            labels[indices[int(row)]] = int(column)
                    else:
                        # 窗口行数多于簇数时无法全不撞，按最高相似度降序贪心挑空簇，剩的归最近簇。
                        used: set[int] = set()
                        order = np.argsort(-similarities.max(axis=1), kind="stable")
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
                        # 簇空了就把中心挪到离所有中心最远的样本上，别让这簇白占名额。
                        best_similarities = (matrix @ center_matrix.T).max(axis=1)
                        farthest = int(np.argmin(best_similarities))
                        center_matrix[cluster] = matrix[farthest]
                # 标签完全不再变化即视为收敛，提前收工。
                if np.array_equal(previous, labels):
                    break
            # 迭代后仍有空簇说明这个 `count` 不可行，不记录快照。
            if len(np.unique(labels)) != count:
                continue
            snapshots[count] = (
                labels,
                compute_centroids(matrix, labels, weight_vector, count),
            )

    # 连 k-means 都没产出可行划分，只能返回单簇结果，至少别崩给杂鱼看。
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
    # 给每个候选簇数的快照打 silhouette 分，取分最高者；同分时 `-count` 更大即簇数更少者胜出。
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
