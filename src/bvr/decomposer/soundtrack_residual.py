"""Correct residual copies of a rendered speaker, and check orphan turn evidence."""

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .context import _DecomposerContext
from .sung_evidence import scores
from .types import _MusicFirstState, _SpeechCandidate


def unsupported_turn(engine: _DecomposerContext, c: _SpeechCandidate) -> bool:
    r = engine.sample_rate
    if (
        len(c.clips) != 1
        or c.duration >= min(0.45, engine.config.min_speaker_track_seconds)
        or c.speaker_id
    ):
        return False
    x = c.audio[round(c.start * r) : round(c.clips[0][1] * r)]
    if not len(x):
        return False
    pad = round(0.40 * r)
    speech = scores(engine, x)["speech"]
    padded = normalize_level(np.pad(x, (pad, pad)))
    tag = scores(engine, padded)
    return (
        speech < 0.20
        and tag["speech"] < 0.20
        and max(tag["music"], tag["singing"]) > 0.35
        and not engine._segmenter.segments(padded, r)
    )


def restore_projection(
    voice: np.ndarray, mix: np.ndarray, prior: np.ndarray, rate: int
) -> np.ndarray | None:
    """Adjust only the waveform already owned by the track; never add an unknown source."""
    if len(voice) < rate * 0.30:
        return None
    n = 512
    hop = 128
    spec = lambda z: stft(z, nperseg=n, noverlap=n - hop)[2]
    v, m, z = map(spec, (voice, mix, prior))
    power = abs(z) ** 2
    update = np.zeros_like(z)
    # Fit gains twice on interleaved time frames, in short frequency bands.
    for lo in range(0, z.shape[1], 32):
        sl = slice(lo, lo + 32)
        for a, b in [(2, 10), (10, 23), (23, 48), (48, 96), (96, 174), (174, 257)]:
            zs = z[a:b, sl]
            vs = v[a:b, sl]
            ms = m[a:b, sl]
            pw = power[a:b, sl]
            if pw.size == 0 or np.sum(pw) < 1e-6:
                continue
            gains = []
            for k in range(2):
                c = zs[:, k::2]
                p = float(pw[:, k::2].sum())
                target = vs[:, k::2]
                original = ms[:, k::2]
                cross = float(np.vdot(c, target).real)
                verify = float(np.vdot(c, original).real)
                if (
                    p < 1e-9
                    or cross < 0.90 * np.sqrt(p * np.vdot(target, target).real)
                    or verify < 0.35 * np.sqrt(p * np.vdot(original, original).real)
                ):
                    break
                g = cross / p
                h = verify / p
                if (g - 1) * (h - 1) <= 0:
                    break
                gains.append(np.sign(g - 1) * min(abs(g - 1), abs(h - 1)))
            if (
                len(gains) != 2
                or abs(gains[0] - gains[1]) > 0.18
                or gains[0] * gains[1] <= 0
            ):
                continue
            correction = float(np.clip(np.mean(gains), -0.45, 0.55))
            if abs(correction) > 0.065:
                update[a:b, sl] = zs * correction
    change = istft(update, nperseg=n, noverlap=n - hop)[1][: len(prior)].astype(
        "float32"
    )
    if np.linalg.norm(change) < 0.028 * np.linalg.norm(prior):
        return None
    # Retain the original support, including zeros and both clip boundaries.
    change[prior == 0] = 0
    return change


def calibrated(
    engine: _DecomposerContext,
    state: _MusicFirstState,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], list[tuple[float, float]]]:
    rate = engine.sample_rate
    out = []
    spans = []
    for i, t in enumerate(tracks):
        signal = None
        for s, e, _ in t.clips:
            if e - s < 0.45 or any(
                s < b and a < e for a, b in state.vocal_music_intervals
            ):
                continue
            sl = slice(round(s * rate), round(e * rate))
            old = t.audio[sl]
            other = sum(
                (q.audio[sl] for j, q in enumerate(tracks) if j != i),
                start=np.zeros_like(old),
            )
            voice = state.vocals_scaled[sl] - other
            if (
                np.linalg.norm(other) > 0.08 * np.linalg.norm(old)
                or len(old) < rate * 0.3
            ):
                continue
            if scores(engine, old)["speech"] < 0.70:
                continue
            delta = restore_projection(voice, mix[sl] - other, old, rate)
            if delta is None:
                continue
            if signal is None:
                signal = t.audio.copy()
            signal[sl] += delta
            spans.append((s, e))
        out.append(
            replace(
                t, audio=signal, origins=(*t.origins, "soundtrack:residual_projection")
            )
            if signal is not None
            else t
        )
    return out, spans
