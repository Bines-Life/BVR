"""Keep only the part of a candidate retrieved with disjoint in-file speaker cues."""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from .music_first_activity import _fit_music_stems
from .soundtrack_word_identity import _reference
from .sung_evidence import correlation


def compatible_vocal_image(engine, block, offset, part):
    stems = _fit_music_stems(block, *engine._music.separate(block, engine.sample_rate))
    if stems is None:
        return False
    dry = stems[0][offset : offset + len(part)]
    n = len(part)
    # A whole-syllable score can hide a second voice that only joins halfway
    # through it. Check its two halves and the region across their boundary.
    windows = [(0, n), (0, n // 2), (n // 4, 3 * n // 4), (n // 2, n)]
    for lo, hi in windows:
        z, q = dry[lo:hi], part[lo:hi]
        gain = np.clip((z @ q) / max(1e-12, q @ q), 0, 2)
        if (
            np.linalg.norm(z - gain * q) > 0.2 * np.linalg.norm(q)
            and correlation(z, q) <= 0.83
        ):
            return False
    return True


def _image(engine, query, prompt, foil, offset):
    r = engine.sample_rate
    rep = _reference(query, r)
    competitor = np.roll(_reference(foil, r), offset) * 0.7
    outputs = [
        engine._extractor.extract(rep + sign * competitor, reference=prompt)
        for sign in (-1, 1)
    ]
    period = len(query) + round(0.064 * r)
    # Repeat a query at different positions against the continuous rival. An
    # extractor can take a few hundred ms to settle or temporarily follow the
    # rival; one arbitrary copy is not a calibration of its sensitivity.
    repeats = range(period, len(rep) - len(query) + 1, period)
    aligned = []
    for start in repeats:
        a, b = (z[start : start + len(query)] for z in outputs)
        if correlation(a, b) >= 0.45:
            aligned.append((a + b) * 0.5)
    if len(aligned) < max(2, len(repeats) // 2 + 1):
        return None
    # Reference audio never enters the export: these estimates only set gains
    # on the original candidate. The unperturbed query has constant polarity.
    return np.median(aligned, axis=0) * (
        np.linalg.norm(query) / max(1e-10, np.linalg.norm(rep[: len(query)]))
    )


def owned_wave(engine, part, anchors, foils):
    spec = lambda x: stft(x, nperseg=512, noverlap=384)[2]
    smooth = lambda x: uniform_filter(x, (3, 5), mode="nearest")
    h = spec(part)
    power = np.maximum(1e-14, smooth(abs(h) ** 2))
    masks = []
    for i, (cue, holdout) in enumerate(
        [(anchors[0], anchors[-1]), (anchors[-1], anchors[0])]
    ):
        r = engine.sample_rate
        prompt = _reference(cue, r)
        foil = foils[i % len(foils)]
        offset = round((0.18 + 0.22 * i) * r)
        calibration = _image(engine, holdout, prompt, foil, offset)
        estimate = _image(engine, part, prompt, foil, offset)
        if calibration is None or estimate is None:
            return None
        sensitivity = float(calibration @ holdout) / max(
            1e-12, float(holdout @ holdout)
        )
        if sensitivity < 0.10 or correlation(calibration, holdout) < 0.48:
            return None
        gain = np.clip(1 / sensitivity, 0.65, 1.75)
        masks.append(
            np.clip(gain * smooth((spec(estimate) * h.conj()).real) / power, 0, 1)
        )
    move = istft(h * np.minimum(*masks), nperseg=512, noverlap=384)[1][
        : len(part)
    ].astype("float32")
    return move if np.linalg.norm(move) > 0.16 * np.linalg.norm(part) else None
