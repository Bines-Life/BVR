"""Recover complete speakers from independently corroborated fragment groups."""

from __future__ import annotations

import numpy as np

from ..errors import BvrError
from .remix_checks import follows_gain, survives_exclusions
from .remix_conservation import anchored_fit, retains_fragments
from .remix_residual import agreed_corrections, supported_residual
from .remix_sources import checked_render, group_sources
from .residual_witness import explains_mixture


def verified_fragment_remix(engine, mix, old, views):
    # A complete existing group can be recovered without inventing speech
    # from the leftover mixture or relying on how many slots a model has.
    rate = engine.sample_rate
    witness = getattr(engine, "_wideband", None)
    if (
        witness is None
        or not witness.available
        or not 3 <= len(old) <= 6
        or not 2 * rate <= len(mix) <= 8 * rate
        or not explains_mixture(mix, np.stack([c.audio for c in old]), rate)
    ):
        return None
    s = group_sources(engine, mix, old, views, 2)
    if s is None or not follows_gain(mix, s.sums, s.wide, witness, rate):
        return None
    base = checked_render(engine, mix, s, s.sums)
    if base is None:
        return None
    # An optional spectral repair must not invalidate a corroborated sum.
    try:
        y = supported_residual(
            mix, s.sums, s.narrow, s.wide, s.clips, rate, engine.config.fade_ms
        )
        if (
            np.linalg.norm(y - s.sums) > 0.01 * np.linalg.norm(s.sums)
            and np.linalg.norm(mix - y.sum(axis=0)) < np.linalg.norm(base[1])
            and explains_mixture(mix, y, rate)
            and follows_gain(mix, y, s.wide, witness, rate)
        ):
            found = checked_render(engine, mix, s, y)
            if found is not None:
                return found
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return base


def verified_fragment_triplet(engine, mix, old, views):
    s = group_sources(engine, mix, old, views, 3)
    if s is None:
        return None
    rate = engine.sample_rate
    y, narrow, wide = agreed_corrections(
        mix, s.sums, s.narrow, s.wide, s.clips, rate, engine.config.fade_ms
    )
    retained = [i for i, g in enumerate(s.pieces) if len(g) == 1]
    if not anchored_fit(
        mix, s.previous, y, narrow, wide, retained, rate
    ) or not survives_exclusions(mix, y, wide, engine._wideband, rate):
        return None
    return checked_render(engine, mix, s, y, conserve=retains_fragments)
