"""匿名原型匹配的辅助函数喵。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..embedding import l2_normalize
from .types import PrototypeMatch


def match_to_prototypes(
    embedding: np.ndarray, prototypes: Sequence[np.ndarray]
) -> PrototypeMatch | None:
    """返回最接近的匿名说话人原型及其第二名喵；原型列表为空时返回 `None`。

    结果里带 `margin`（第一名与第二名的余弦相似度差），只有单个原型时竞争者与差值为 `None`。
    """
    if not prototypes:
        return None
    vector = l2_normalize(embedding)
    # 原型先各自 L2 归一化，点积就直接等于余弦相似度，省得反复算范数。
    normalized = np.stack([l2_normalize(item) for item in prototypes])
    similarities = normalized @ vector
    order = np.argsort(-similarities, kind="stable")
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
