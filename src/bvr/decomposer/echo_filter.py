"""Estimate a sparse stationary echo from recurring peaks in the real cepstrum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, sosfilt


@dataclass(frozen=True)
class EchoPath:
    taps: tuple[tuple[int, float], ...]

    def apply(self, dry: np.ndarray) -> np.ndarray:
        wet = dry.copy()
        for lag, gain in self.taps:
            wet[lag:] += gain * dry[:-lag]
        return wet

    def invert(self, wet: np.ndarray) -> np.ndarray:
        # Pad beyond the decay of the stable inverse. Do not wrap the tail of
        # the recording into the beginning, including clipped final echoes.
        bound = sum(abs(g) for _, g in self.taps)
        if not bound:
            return wet.copy()
        tail = max(i for i, _ in self.taps) * int(np.ceil(np.log(1e-7) / np.log(bound)))
        n = next_fast_len(len(wet) + tail)
        h = np.zeros(n)
        h[0] = 1
        for k, g in self.taps:
            h[k] = g
        return irfft(rfft(wet, n) / rfft(h), n)[: len(wet)].astype("float32")


def _lag(x: np.ndarray, rate: int) -> int | None:
    size = rate
    n = next_fast_len(2 * size)
    hop = size // 2
    starts = np.arange(0, len(x) - size + 1, hop)
    starts = starts[
        np.linspace(0, len(starts) - 1, min(40, len(starts))).round().astype(int)
    ]
    if len(starts) < 3:
        return None
    frames = np.stack([x[i : i + size] for i in starts])
    power = np.mean(frames**2, axis=1)
    frames = frames[power > max(1e-10, 0.015 * float(power.max()))]
    if len(frames) < 3:
        return None
    spectrum = np.abs(rfft(frames * np.hanning(size), n, axis=-1)) ** 2
    freq = np.fft.rfftfreq(n, 1 / rate)
    use = (freq >= 250) & (freq <= 3800)
    log = np.log(np.maximum(spectrum, 1e-12 * spectrum.max(axis=1, keepdims=True)))
    log -= log[:, use].mean(axis=1, keepdims=True)
    cep = irfft(log * use, n, axis=-1)
    lo, hi = round(0.028 * rate), round(0.275 * rate)
    vals = cep[:, lo:hi]
    median = np.median(vals, axis=0)
    j = int(np.argmax(abs(median)))
    peak = median[j]
    if (
        abs(peak) < max(0.026, 9 * np.median(abs(median)))
        or np.mean(vals[:, j] * np.sign(peak) > 0.012) < 0.64
    ):
        return None
    return lo + j


def _fit(wet_white: np.ndarray, taps: dict[int, float]) -> EchoPath | None:
    # Minimise delayed correlation of the inverse-filtered signal. Fit all
    # coefficients together: two reflections also correlate at their difference.
    for _ in range(8):
        bound = sum(abs(g) for g in taps.values())
        if bound >= 0.90:
            return None
        path = EchoPath(tuple(sorted(taps.items())))
        dry = path.invert(wet_white) if bound else wet_white
        e = float(dry @ dry)
        corrections = {i: float(dry[i:] @ dry[:-i]) / max(e, 1e-12) for i in taps}
        if max(map(abs, corrections.values())) < 0.002:
            break
        for i, g in corrections.items():
            taps[i] += g
    if (
        sum(abs(g) for g in taps.values()) >= 0.90
        or max(abs(g) for g in taps.values()) >= 0.72
    ):
        return None
    return EchoPath(tuple(sorted(taps.items())))


def _whiten(x: np.ndarray, rate: int) -> np.ndarray:
    white = sosfilt(
        butter(3, (350, 3200), btype="bandpass", fs=rate, output="sos"), x
    ).astype("float32")
    white[1:] -= 0.91 * white[:-1]
    return white


def _stationary(dry: np.ndarray, path: EchoPath, rate: int) -> bool:
    # An edit can leave an excellent median lag despite changing the actual
    # path halfway through. An inverse that inserts an anti-echo during a
    # substantial passage is not a room model for this recording.
    z = _whiten(dry, rate)
    for lag, gain in path.taps:
        a, b = z[lag:], z[:-lag]
        step = rate
        power = []
        error = []
        for lo in range(0, len(a), step):
            u, v = a[lo : lo + step], b[lo : lo + step]
            e = float(v @ v)
            power.append(e)
            error.append(abs(float(u @ v)) / max(1e-12, e))
        energy = np.asarray(power)
        live = energy > 0.04 * energy.max()
        if np.any(live & (np.asarray(error) > max(0.17, 0.60 * abs(gain)))):
            return False
    return True


def estimate_echo(x: np.ndarray, rate: int) -> EchoPath | None:
    if len(x) < 2 * rate or rate < 8000:
        return None
    dry = x
    white = None
    taps: dict[int, float] = {}
    path = None
    for _ in range(4):
        lag = _lag(dry, rate)
        if lag is None:
            break
        if any(abs(k - lag) < 4 for k in taps):
            return None
        taps[lag] = 0.0
        if white is None:
            white = _whiten(x, rate)
        # Fit on bounded continuous excerpts rather than allocating a full
        # recording for every inverse-filter trial.
        fit = white
        if len(white) > 30 * rate:
            fit = np.concatenate(
                [
                    white[i : i + 3 * rate]
                    for i in np.linspace(0, len(white) - 3 * rate, 8).astype(int)
                ]
            )
        proposal = _fit(fit, taps)
        if proposal is None or abs(taps[lag]) < 0.085:
            return None
        dry = proposal.invert(x)
        path = proposal
    if path is None or _lag(dry, rate) is not None or not _stationary(dry, path, rate):
        return None
    return path
