"""Check whether existing speech stems carry a direct voice or a delayed image."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .echo_filter import EchoPath
from .sung_evidence import correlation
from .types import _SpeechCandidate


def source_matrix(voices, path, lo, hi):
    data = []
    for z in voices:
        data.append(z[lo:hi])
        for lag, g in path.taps:
            v = np.zeros(hi - lo, dtype=z.dtype)
            first = max(lag, lo)
            if hi > first:
                v[first - lo :] = np.sign(g) * z[first - lag : hi - lag]
            data.append(v)
    return np.stack(data)


def guide_energy(target, voices, path, rate):
    """Count direct, reflected and unexplained energy, constrained to causal lags.

    Fit two frequency bands because the old separator can color each stem.
    Bound working memory by a single phrase, including filter warm-up.
    """
    rows = len(path.taps) + 1
    sos = butter(3, 1100, fs=rate, btype="lowpass", output="sos")
    results = []
    size = round(0.48 * rate)
    for lo in range(0, len(target), size):
        start = max(0, lo - round(0.025 * rate))
        stop = min(len(target), lo + size)
        skip = lo - start
        src = source_matrix(voices, path, start, stop)
        low = sosfilt(sos, src, axis=1)[:, skip:]
        src = src[:, skip:]
        yt = sosfilt(sos, target[start:stop])[skip:]
        t0 = target[lo:stop]
        vals = np.zeros(4)
        for matrix, t in ((low, yt), (src - low, t0 - yt)):
            m = matrix.T
            coef = np.clip(np.linalg.lstsq(m, t, rcond=None)[0], 0.0, 2.0)
            immediate = m[:, ::rows] @ coef[::rows]
            pred = m @ coef
            echo = pred - immediate
            err = t - pred
            vals += np.array([t @ t, err @ err, immediate @ immediate, echo @ echo])
        results.append(vals)
    return np.array(results).T


def reflection_exceptions(
    old: list[_SpeechCandidate], direct: np.ndarray, path: EchoPath, rate: int
) -> list[tuple[int, int]] | None:
    if len(old) < 2:
        return None
    suspect: set[tuple[int, int]] = set()
    primary = 0
    delayed = 0
    for c in old:
        energy, err, main, echo = guide_energy(c.audio, [direct], path, rate)
        total = energy.sum()
        if total < 1e-9:
            return None
        if main.sum() > 0.74 * total and err.sum() < 0.20 * total:
            primary += 1
        elif (
            echo.sum() > 0.40 * total
            and echo.sum() > 3 * main.sum()
            and err.sum() < 0.56 * total
            and energy[err > 0.72 * energy].sum() < 0.25 * total
        ):
            size = round(0.48 * rate)
            for t in np.flatnonzero(
                (energy > 0.10 * energy.max())
                & (err > 0.82 * energy)
                & (echo < 0.12 * energy)
            ):
                suspect.add((int(t) * size, min((int(t) + 1) * size, len(direct))))
            delayed += 1
        else:
            return None
    return sorted(suspect) if primary == 1 and delayed == len(old) - 1 else None


def preserves_echo_guides(old, wet, dry, path, rate):
    # A track already carrying distinct words must be explained by speech of
    # the same identity (or, for an anonymous track, a combination of voices).
    for g in old:
        eligible = [
            z.audio
            for z, c in zip(dry, wet, strict=True)
            if not g.speaker_id or g.speaker_id == c.speaker_id
        ]
        if not eligible:
            return False
        energy, err, _, _ = guide_energy(g.audio, eligible, path, rate)
        total = energy.sum()
        if (
            total <= 1e-9
            or err.sum() > 0.38 * total
            or energy[err > 0.70 * energy].sum() > 0.10 * total
        ):
            return False
    return True


def guide_order(
    guides: list[_SpeechCandidate], wet: list[_SpeechCandidate]
) -> list[_SpeechCandidate]:
    """Keep an old anonymous slot first when it clearly identifies one new voice."""
    used: list[int] = []
    for g in guides:
        scores = [correlation(g.audio, c.audio) for c in wet]
        j = int(np.argmax(scores))
        if (
            j in used
            or scores[j] < 0.55
            or any(s > scores[j] - 0.15 for k, s in enumerate(scores) if k != j)
        ):
            continue
        if g.speaker_id and g.speaker_id != wet[j].speaker_id:
            continue
        used.append(j)
    return [wet[k] for k in (*used, *(i for i in range(len(wet)) if i not in used))]
