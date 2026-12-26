"""匿名原型匹配的辅助函数喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..embedding import l2_normalize
from .constants import MIN_CENTERING_COMMON_RATIO
from .metrics import center_embeddings, should_center_embeddings
from .types import PrototypeMatch


def match_to_prototypes(
    embedding: np.ndarray,
    prototypes: Sequence[np.ndarray],
    *,
    center: bool = True,
) -> PrototypeMatch | None:
    """返回最接近的匿名说话人原型及其第二名喵；原型列表为空时返回 `None`。

    原型不少于 3 个且存在明显公共方向时，先按去均值后的余弦排序，降低全体共享分量
    对排名的干扰；返回的 `similarity` 与 `competitor_similarity` 仍是原空间余弦，
    方便沿用现有阈值。`center=False` 可强制使用原始余弦排序。
    结果里带 `margin`（返回的第一名与第二名的原始余弦差），只有单个原型时竞争者与差值为 `None`。
    """
    if not prototypes:
        return None
    vector = l2_normalize(embedding)
    # 原型先各自 L2 归一化，点积就直接等于余弦相似度，省得反复算范数。
    normalized = np.stack([l2_normalize(item) for item in prototypes]).astype(
        np.float64
    )
    similarities = normalized @ vector
    ranking_scores = similarities
    if (
        center
        and len(normalized) >= 3
        and should_center_embeddings(
            normalized, min_ratio=MIN_CENTERING_COMMON_RATIO
        )
    ):
        centered_prototypes, mean = center_embeddings(normalized)
        centered_query = vector.astype(np.float64) - mean
        query_norm = float(np.linalg.norm(centered_query))
        if query_norm > 1e-12:
            ranking_scores = centered_prototypes @ (centered_query / query_norm)
    order = np.argsort(-ranking_scores, kind="stable")
    top = int(order[0])
    top_score = float(similarities[top])
    if len(order) == 1:
        return PrototypeMatch(top, top_score, None, None, None)
    runner_up = int(order[1])
    runner_score = float(similarities[runner_up])
    return PrototypeMatch(
        index=top,
        similarity=top_score,
        competitor_index=runner_up,
        competitor_similarity=runner_score,
        margin=top_score - runner_score,
    )
