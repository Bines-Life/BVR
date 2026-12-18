"""Anonymous prototype matching helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..embedding import l2_normalize
from .types import PrototypeMatch


def match_to_prototypes(
    embedding: np.ndarray, prototypes: Sequence[np.ndarray]
) -> PrototypeMatch | None:
    """Return the closest anonymous speaker prototype and its runner-up."""
    if not prototypes:
        return None
    vector = l2_normalize(embedding)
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
