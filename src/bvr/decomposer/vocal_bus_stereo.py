"""Use actual left/right observations to refine already verified dialogue images."""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np
from scipy.signal import istft, stft

from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .shift_consensus import disputed_tiles, separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role
from .types import _SpeechCandidate
from .vocal_bus_edges import supported_edges
from .vocal_bus_evidence import side_explained

ORIGIN = "sepformer:verified_channel_dialogue"


def _observe(
    engine: _DecomposerContext, channel: np.ndarray, prior: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    rate = engine.sample_rate
    for v in stable_groups(
        separation_views(engine, channel), channel, len(prior), rate
    ):
        images = np.stack(project_speech(channel, list(v), rate))
        power = (prior * prior).sum(1)
        dot = prior @ images.T
        aff = dot / np.maximum(
            1e-12, np.sqrt(power[:, None]) * np.linalg.norm(images, axis=1)
        )
        for order in permutations(range(len(prior))):
            match = aff[:, list(order)]
            if (
                np.min(np.diag(match)) < 0.92
                or np.max(np.abs(match[~np.eye(len(prior), dtype=bool)])) > 0.20
            ):
                continue
            z = images[list(order)]
            g = np.diag(dot[:, list(order)]) / np.maximum(power, 1e-12)
            if not (0.12 <= g.min() and g.max() <= 2.1) or np.any(
                disputed_tiles(prior * g[:, None], z, rate)
            ):
                continue
            return z, g
    return None


def channel_estimate(
    dry: np.ndarray, side: np.ndarray, images: np.ndarray, gains: np.ndarray, rate: int
) -> np.ndarray:
    # Fit the two observations to one mono image per person, giving the ear
    # in which they are louder a larger weight. Restore the exact dry sum.
    g = gains / gains.mean(0)
    pan = ((g[0] - g[1]) / 2)[:, None, None]
    joined = (g[:, :, None] * images).sum(0) / np.sum(g * g, axis=0)[:, None]
    stems = project_speech(dry, list(joined), rate)

    def spec(x):
        return stft(x, nperseg=512, noverlap=384)[2]

    z = spec(np.stack(stems))
    power = abs(z) ** 2 + 1e-16
    weights = power / power.sum(0)
    mean = (weights * pan).sum(0)
    var = (weights * (pan - mean) ** 2).sum(0)
    # Constrain the side as a second observation. Centering the pan factors
    # makes the correction sum to zero. Regularization limits amplification
    # where a bin contains only one source or coincident pan positions.
    remainder = spec(side) - (z * pan).sum(0)
    z += weights * (pan - mean) * remainder / (0.2**2 + var)
    return istft(z, nperseg=512, noverlap=384)[1][..., : len(dry)].astype("float32")


def stereo_images(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    side: np.ndarray,
    parts: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    if side_explained(side, parts, mix, rate):
        return parts
    if len(parts) not in (2, 3):
        return None
    prior = np.stack([c.audio for c in parts])
    p = np.linalg.lstsq(prior.T, side, rcond=None)[0]
    if np.linalg.norm(side - prior.T @ p) > 0.40 * np.linalg.norm(side):
        return None
    ears = []
    gains = []
    for sign in (1, -1):
        found = _observe(engine, dry + sign * side, prior)
        if found is None:
            return None
        z, g = found
        if np.max(abs(g - (1 + sign * p))) > 0.20:
            return None
        ears.append(z)
        gains.append(g)
    gs = np.stack(gains)
    if np.max(abs(gs.sum(0) - 2)) > 0.20:
        return None
    new = []
    images = np.stack(ears)
    estimates = channel_estimate(dry, side, images, gs, rate)
    pan = (gs[0] - gs[1]) / gs.sum(0)
    unexplained = side - pan @ estimates
    for i, (old, z) in enumerate(zip(parts, estimates, strict=True)):
        if not consistent_role(engine, z, "speech"):
            return None
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
        c = supported_edges(
            c,
            z,
            images[:, i],
            gs[:, i],
            unexplained + pan[i] * z,
            pan[i],
            rate,
            engine.config.fade_ms,
        )
        new.append(replace(c, origins=(*old.origins, ORIGIN)))
    engine._assign_known_identities(new)
    if any(
        c.identity_ambiguous or c.speaker_id != old.speaker_id
        for c, old in zip(new, parts, strict=True)
    ):
        return None
    signals = [c.audio for c in new]
    if not side_explained(side, new, mix, rate) or not all(
        confirms_activity(engine, z, signals, new) for z in (dry, mix)
    ):
        return None
    # Check the actual export against each ear again after fusion and VAD.
    for ear, g in zip(ears, gains, strict=True):
        a = np.stack(signals) * g[:, None]
        if np.any(disputed_tiles(a, ear, rate)):
            return None
    return new
