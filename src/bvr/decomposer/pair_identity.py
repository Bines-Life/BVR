"""两套声纹模型复核同一对说话人的跨窗身份。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..audio import normalize_level
from .context import _DecomposerContext
from .identity_review import model_vectors
from .sung_evidence import correlation


def verified_owner(
    engine: _DecomposerContext, voices: np.ndarray
) -> Callable[[np.ndarray], int | None] | None:
    """两人必须相互独立，各自的前后半段同属一人。返回额外片段的身份判别函数。"""
    models, _ = engine._identity_models()
    if models is None or len(models) != 2:
        return None
    if not all(callable(getattr(m, "embed", None)) for m in models):
        return None
    nets = [m.embed for m in models]
    rate = engine.sample_rate

    def vectors(x: np.ndarray) -> np.ndarray:
        v = model_vectors(nets, normalize_level(x), rate)
        norms = np.linalg.norm(v, axis=1)
        if not np.isfinite(norms).all() or np.min(norms) < 1e-5:
            raise ValueError("声纹无效")
        return v

    centers = [vectors(x) for x in voices]
    if not all(
        correlation(a, b) < ceiling
        for a, b, ceiling in zip(*centers, (0.50, 0.40), strict=True)
    ):
        return None
    margin = max(0.1, engine.config.extraction_consistency_margin)
    threshold = max(0.35, engine.config.extraction_consistency_threshold)

    def owner(x: np.ndarray) -> int | None:
        query = vectors(x)
        scores = np.array(
            [
                [correlation(a, b) for a, b in zip(query, center, strict=True)]
                for center in centers
            ]
        )
        i = int(np.argmax(scores[:, 0]))
        if np.all(scores[i] >= (max(threshold, 0.50), threshold)) and np.all(
            scores[i] - scores[1 - i] >= margin
        ):
            return i
        return None

    for i, x in enumerate(voices):
        if any(owner(part) != i for part in np.array_split(x, 2)):
            return None
    return owner
