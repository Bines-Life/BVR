"""Estimate two stable stereo positions from speech-band time-frequency bins."""

import numpy as np

from ..audio import MasterAudio


def stereo_pan_pair(master: MasterAudio) -> tuple[float, float] | None:
    """Find two repeated mid/side ratios in speech-band time-frequency bins."""
    if master.channels != 2:
        return None
    size = max(16, round(0.032 * master.sample_rate))
    count = min(384, master.frame_count // size)
    if count < 12:
        return None
    starts = np.linspace(0, master.frame_count - size, count, dtype=int)
    frames = master.samples[starts[:, None] + np.arange(size)]
    bins = np.fft.rfftfreq(size, 1 / master.sample_rate)
    spectrum = np.fft.rfft(frames * np.hanning(size)[None, :, None], axis=1)
    spectrum = spectrum[:, (bins >= 100) & (bins <= 4000), :]
    if not spectrum.shape[1]:
        return None
    mid = spectrum.mean(axis=2)
    side = (spectrum[:, :, 0] - spectrum[:, :, 1]) * 0.5
    power = abs(mid) ** 2
    use = (power > power.max() * 1e-4) & (power > power.max(axis=1)[:, None] * 0.002)
    if not np.any(use):
        return None
    ratios = side[use] / mid[use]
    weights = abs(mid[use])
    # Delays/reverb produce complex ratios. Count them in the denominator,
    # but don't use them as votes for an instantaneous pan.
    real = abs(ratios.imag) < 0.07
    edges = np.linspace(-1.025, 1.025, 42)
    centers = (edges[:-1] + edges[1:]) / 2
    hist, _ = np.histogram(ratios.real[real], edges, weights=weights[real])
    pans: list[float] = []
    for _ in range(2):
        peak = centers[np.argmax(np.convolve(hist, np.ones(3), mode="same"))]
        close = abs(ratios - peak) < 0.10
        if weights[close].sum() < 0.12 * weights.sum():
            return None
        order = np.argsort(ratios.real[close])
        mass = weights[close][order].cumsum()
        pan = float(ratios.real[close][order][np.searchsorted(mass, mass[-1] / 2)])
        pans.append(pan)
        hist[abs(centers - pan) < 0.25] = 0
    # Nearly coincident positions amplify noise during inversion. A diffuse
    # stereo bed or a third strong position doesn't support this two-source model.
    supported = np.minimum(abs(ratios - pans[0]), abs(ratios - pans[1])) < 0.11
    if abs(pans[0] - pans[1]) < 0.40 or weights[supported].sum() < 0.62 * weights.sum():
        return None
    # Two clear speakers can coexist with a quieter third position (such as
    # centered music). Inverting only two positions would inject it into speech.
    other = ~supported & (abs(ratios.imag) < 0.035)
    extra, _ = np.histogram(ratios.real[other], edges, weights=weights[other])
    if extra.max() > 0.05 * weights.sum():
        return None
    return pans[0], pans[1]
