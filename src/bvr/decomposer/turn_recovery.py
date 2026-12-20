"""Recover missing talkers when repeated solo turns identify their overlap waveforms."""

import numpy as np

from ..errors import BvrError
from .context import _DecomposerContext
from .recursive_four import affinity
from .sung_evidence import consistent_role
from .turn_export import eligible, render_turns, verified_export
from .turn_observation import observed_turns
from .turn_sources import turn_images
from .types import _SpeechCandidate


def recover_turns(
    engine: _DecomposerContext,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    if (
        not 1 <= len(old) < min(3, engine.config.max_speakers)
        or not eligible(engine, mix, old)
        or np.linalg.norm(residual) < 0.18 * np.linalg.norm(mix)
    ):
        return None
    try:
        support = observed_turns(engine, mix, len(old) + 1)
        if support is None or not consistent_role(engine, mix, "speech"):
            return None
        images = turn_images(engine, mix, support)
        tracks = render_turns(engine, images) if images is not None else None
        if tracks is None:
            return None
        corr = affinity(
            np.stack([c.audio for c in old]), np.stack([c.audio for c in tracks])
        )
        retained: set[int] = set()
        for guide, row in zip(old, corr, strict=True):
            k = int(np.argmax(row))
            if row[k] > 0.955 and max(abs(np.delete(row, k))) < 0.13:
                if k in retained:
                    return None
                tracks[k] = guide
                retained.add(k)
        return verified_export(engine, mix, old, tracks, support)
    except (BvrError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
