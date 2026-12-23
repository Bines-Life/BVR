"""Recover brief dialogue inside a sung region using context outside the output window."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..errors import BvrError
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .interjection_identity import keep_reader_bursts
from .soundtrack_cues import Cue
from .sung_evidence import correlation
from .types import _SpeechCandidate

ORIGIN = "soundtrack:short_interjection"


def _view(separator, source, cue, flank, width, second):
    # Different waveform offsets and levels on each separator. Neither cue can
    # be copied into the scored center, even when the original center is silent.
    offset = round(0.37 * len(cue)) if second else 0
    ref = np.resize(cue, len(source) + offset)[offset:]
    ref[flank : flank + width] = 0
    taper = max(1, flank // 30)
    ref[flank - taper : flank] *= np.linspace(1, 0, taper)
    ref[-flank : -flank + taper] *= np.linspace(0, 1, taper)
    ref *= min(
        6,
        (1.4 if second else 0.9)
        * np.linalg.norm(source)
        / max(1e-8, np.linalg.norm(ref)),
    )
    outputs = separator.separate(source + ref)
    if outputs is None or len(outputs) < 2:
        return None
    ranks = np.array(
        [
            [correlation(x[:flank], ref[:flank]), correlation(x[-flank:], ref[-flank:])]
            for x in outputs
        ]
    )
    support = ranks.min(axis=1)  # Both sides must indicate the same channel.
    best = int(support.argmax())
    if support[best] <= 0.55 or support[best] - np.delete(support, best).max() < 0.08:
        return None
    return outputs[best][flank : flank + width]


def _proposal(engine, voice, cue, lo, hi, ref_lo, ref_hi):
    r = engine.sample_rate
    hop = round(0.020 * r)
    width, flank = 45 * hop, round(1.05 * r)
    step = width // 2
    taper = np.hanning(width).astype("float32")
    y = np.zeros(hi - lo, "float32")
    scale = np.zeros_like(y)
    for start in range(lo - step, hi, step):
        left, right = start - flank, start + width + flank
        if left < ref_hi and right > ref_lo:
            continue
        source = np.pad(
            voice[max(0, left) : min(len(voice), right)],
            (max(0, -left), max(0, right - len(voice))),
        )
        center = source[flank : flank + width].reshape(-1, hop)
        if not np.any(center):
            continue
        a = _view(engine._pair_separator, source, cue, flank, width, False)
        b = (
            _view(engine._wideband, source, cue, flank, width, True)
            if a is not None
            else None
        )
        win = slice(max(0, lo - start), min(width, hi - start))
        dest = slice(max(0, start - lo), min(hi - lo, start + width - lo))
        scale[dest] += taper[win]
        if a is None or b is None:
            continue
        a, b = a.reshape(-1, hop), b.reshape(-1, hop)
        norms = lambda x: np.linalg.norm(x, axis=1)
        na, nb, nv = map(norms, (a, b, center))
        agree = (a * b).sum(1) > 0.66 * na * nb
        present = (np.minimum(na, nb) > 0.13 * nv) & (nv > 1.0e-7)
        supported = maximum_filter1d((agree & present).astype(float), 3) * (nv > 1.0e-7)
        mid = ((a + b) * 0.5 * supported[:, None]).ravel()
        y[dest] += (mid * taper)[win]
    return y / np.maximum(scale, 1.0e-6)


def _bursts(y, mix, rate):
    """Grow a strong burst into its quieter consonants; reject sustained activity."""
    hop = round(0.020 * rate)

    def frames(z):
        return np.pad(z, (0, -len(z) % hop)).reshape(-1, hop)

    a, x = frames(y), frames(mix)
    ny, nx = np.linalg.norm(a, axis=1), np.linalg.norm(x, axis=1)
    loud = max(1.0e-7, nx.max())
    seed = (ny > np.maximum(0.22 * nx, 0.05 * loud)) & ((a * x).sum(1) > 0.15 * ny * nx)
    weak = ny > np.maximum(0.065 * nx, 0.015 * loud)
    edges = np.flatnonzero(np.diff(np.r_[False, maximum_filter1d(weak, 3), False]))
    spans = []
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        if right - left <= 40 and np.count_nonzero(seed[left:right]) >= 4:
            spans.append((left * hop / rate, min(len(y), right * hop) / rate))
    return spans


def recover_interjection(
    engine: _DecomposerContext,
    mix: np.ndarray,
    voice: np.ndarray,
    cues: list[Cue],
    tracks: list[_SpeechCandidate],
    lo: int,
    hi: int,
) -> tuple[int, np.ndarray, list[tuple[float, float]]] | None:
    r = engine.sample_rate
    if (
        len(tracks) != 1
        or hi - lo < 1.3 * r
        or engine._pair_separator is None
        or engine._wideband is None
    ):
        return None
    eligible = [c for c in cues if 0 <= max(lo - c.hi, c.lo - hi) <= 12 * r]
    if not eligible:
        return None
    c = max(eligible, key=lambda c: min(5 * r, c.hi - c.lo))
    stop = min(c.hi, c.lo + 5 * r)
    cue = tracks[c.owner].audio[c.lo : stop]
    try:
        y = _proposal(engine, voice, cue, lo, hi, c.lo, stop)
    except (BvrError, RuntimeError, ValueError, OSError):
        return None
    spans = _bursts(y, mix[lo:hi], r)
    if not spans:
        return None
    part = _fade_regions(y, r, spans, fade_ms=engine.config.fade_ms)
    kept = keep_reader_bursts(engine, part, spans, [cue])
    return (c.owner, part, kept) if kept else None


def transfer_interjection(track, song, part, lo, hi, spans, rate):
    intervals = [(lo / rate + a, lo / rate + b) for a, b in spans]
    audio = track.audio.copy()
    audio[lo:hi] += part
    song[lo:hi] -= part
    return replace(
        track,
        audio=audio,
        clips=tuple(sorted((*track.clips, *((a, b, 0.85) for a, b in intervals)))),
        origins=tuple(dict.fromkeys((*track.origins, ORIGIN))),
    ), intervals
