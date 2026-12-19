"""Evidence of singing on an isolated source, not merely music under speech."""

from __future__ import annotations

from typing import Literal

import numpy as np

from .._soundscape_taxonomy import family_scores
from ..audio import normalize_level
from .context import _DecomposerContext


def scores(engine: _DecomposerContext, x: np.ndarray) -> dict[str, float]:
    assert engine._semantic is not None
    return family_scores(
        engine._semantic.probabilities(normalize_level(x), engine.sample_rate)
    )


def sung_confidence(engine: _DecomposerContext, x: np.ndarray) -> float:
    """Require explicit singing in the whole excerpt and disjoint sub-excerpts."""
    rate = engine.sample_rate
    if len(x) < 1.8 * rate or np.linalg.norm(x) < 1e-7:
        return 0.0
    whole = scores(engine, x)
    if whole["singing"] < max(0.36, whole["speech"] + 0.10):
        return 0.0
    support = 0
    for part in np.array_split(x, max(2, round(len(x) / (1.6 * rate)))):
        if np.mean(part * part) < 0.015 * np.mean(x * x):
            continue
        s = scores(engine, part)
        if s["speech"] > 0.75 and s["singing"] < 0.20:
            return 0.0
        if s["singing"] >= 0.20 and s["singing"] >= s["speech"] + 0.04:
            support += 1
    return whole["singing"] if support >= 2 else 0.0


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float((a @ b) / max(1e-12, float(np.linalg.norm(a) * np.linalg.norm(b))))


def consistent_role(
    engine: _DecomposerContext, x: np.ndarray, role: Literal["speech", "music"]
) -> bool:
    # Independent time slices must agree about these spatial images throughout
    # the program. Do not treat background music next to a real talker as a song bus.
    rate = engine.sample_rate
    active = False
    floor = 0.015 * float(np.mean(x * x))
    for chunk in np.array_split(x, max(2, round(len(x) / (2.5 * rate)))):
        if not len(chunk) or np.mean(chunk * chunk) <= max(1e-14, floor):
            continue
        s = scores(engine, chunk)
        if role == "speech":
            if s["speech"] < 0.68 or max(s["music"], s["singing"]) > s["speech"] - 0.18:
                return False
        elif s["speech"] > 0.28 or s["music"] < 0.38:
            return False
        active = True
    return active
