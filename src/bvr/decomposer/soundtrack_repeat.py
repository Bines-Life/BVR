"""Verify a remaining copy of repaired dialogue before removing it from a song."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..audio import normalize_level
from .music_first_activity import _fit_music_stems
from .soundtrack_copy import supported_copy
from .sung_evidence import correlation, scores


def _shared_bins(lane, residual_voice, prior):
    spectrum = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    a, b, c = map(spectrum, (lane, residual_voice, prior))
    mean = lambda z: uniform_filter(z.astype("float64"), size=(3, 5), mode="nearest")
    ab = np.clip(
        mean((a * b.conj()).real) / np.maximum(1.0e-12, mean(abs(a) ** 2)), 0, 1
    )
    # A different word sung at the same time can have the same harmonics but
    # will not keep the same phase relationship across nearby frames.
    rel = a * c.conj()
    coherent = np.hypot(mean(rel.real), mean(rel.imag)) / np.sqrt(
        np.maximum(1.0e-16, mean(abs(a) ** 2) * mean(abs(c) ** 2))
    )
    signal = istft(
        a * ab * np.clip((coherent - 0.30) / 0.45, 0, 1), nperseg=512, noverlap=384
    )[1][: len(lane)].astype("float32")
    signal[prior == 0] = 0
    return signal


def remaining_words(engine, mix, voice, prior, cues, owner, lo, hi):
    rate = engine.sample_rate
    refs = [c for c in cues if c.owner == owner and (c.hi <= lo or c.lo >= hi)]
    rivals = [c.vector for c in cues if c.owner != owner and (c.hi <= lo or c.lo >= hi)]
    if (
        len(refs) < 2
        or engine._blind_separator is None
        or engine._pair_separator is None
        or engine._wideband is None
        or engine._music is None
    ):
        return None
    left = voice - prior
    norm = np.linalg.norm
    if (
        norm(left) < 0.10 * norm(voice)
        or norm(prior) < 0.48 * norm(voice)
        or scores(engine, left)["speech"] < 0.85
    ):
        return None
    pair = engine._pair_separator.separate(left)
    if pair is None or len(pair) != 2:
        return None
    vec = [engine._embedder.embed(normalize_level(lane), rate) for lane in pair]
    found = []
    for j in range(2):
        a, b = vec[j], vec[1 - j]
        competing = max((float(c @ a) for c in rivals), default=-1)
        # Require two independent utterances that both prefer this source to the
        # competing lane and owner. Pool them to reduce single-excerpt variation.
        matches = [
            c
            for c in refs
            if c.vector @ (a - b) > 0.10
            and c.vector @ a > competing + engine.config.extraction_consistency_margin
        ]
        verified = any(
            (c.hi <= d.lo or d.hi <= c.lo)
            and (c.vector + d.vector) @ a / 2
            >= engine.config.music_first_speaker_similarity
            for m, c in enumerate(matches)
            for d in matches[m + 1 :]
        )
        if verified and scores(engine, pair[j])["speech"] > 0.85:
            found.append(j)
    if len(found) != 1:
        return None
    j = found[0]
    target, other = pair[j], pair[1 - j]
    for model in (engine._wideband, engine._blind_separator):
        outs = model.separate(left)
        if outs is None:
            return None
        similar = max(outs, key=lambda z: correlation(z, target))
        score = correlation(similar, target)
        if score < 0.70 or score - abs(correlation(similar, other)) < 0.26:
            return None
    actual = mix - prior
    fitted = _fit_music_stems(actual, *engine._music.separate(actual, rate))
    if fitted is None:
        return None
    delta = _shared_bins(target, fitted[0], prior)
    if norm(delta) < 0.12 * norm(left) or norm(left - delta) >= 0.96 * norm(left):
        return None
    # The first subtraction is intentionally limited to the independent vocal
    # estimate. Recover a remaining copy only where the original mix confirms it.
    tail = supported_copy(target - delta, left - delta, actual - delta, prior, other)
    if norm(left - delta - tail) < 0.97 * norm(left - delta):
        delta += tail
    return delta
