"""Refine existing, independently matched images; never infer a speaker from a mask."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from .residual_witness import aligned_observations, corroborated
from .shift_consensus import separation_views
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges

ORIGIN = "sepformer:consensus_spectrum"


def consensus_spectrum(x, estimates):
    # A single shift can leak a different voice into an otherwise quiet bin.
    # Take the median of the real and imaginary parts separately to retain
    # phase, then distribute only the remaining mixture error across sources.
    def spec(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    spectra = spec(np.stack(estimates))
    power = abs(spectra) ** 2 + 1e-16
    weights = np.median(power / power.sum(axis=1, keepdims=True), axis=0)
    weights /= weights.sum(axis=0)
    center = np.median(spectra.real, axis=0) + 1j * np.median(spectra.imag, axis=0)
    center += weights * (spec(x) - center.sum(axis=0))
    return istft(center, nperseg=512, noverlap=384)[1][..., : len(x)].astype("float32")


def refine_phrase(engine, x, parts, disputed):
    if len(parts) != 3 or not disputed:
        return None
    rate = engine.sample_rate
    prior = np.stack([c.audio for c in parts])
    views = [
        np.stack(project_speech(x, list(v), rate)) for v in separation_views(engine, x)
    ]
    aligned = aligned_observations(prior, views, rate)
    if aligned is None:
        return None
    new = []
    for i, (old, z) in enumerate(
        zip(parts, consensus_spectrum(x, [prior, *aligned]), strict=True)
    ):
        if i not in disputed:
            new.append(old)
            continue
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
        new.append(replace(c, origins=(*old.origins, ORIGIN)))
    engine._assign_known_identities([new[i] for i in disputed])
    if any(
        c.identity_ambiguous or c.speaker_id != old.speaker_id
        for c, old in zip(new, parts, strict=True)
    ):
        return None
    return (
        new if corroborated(x, np.stack([c.audio for c in new]), views, rate) else None
    )
