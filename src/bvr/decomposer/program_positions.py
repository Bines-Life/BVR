"""Estimate stationary dialogue and program-audio positions from changing source levels."""

from __future__ import annotations

import numpy as np
from scipy.signal import stft


def _position_estimate(x: np.ndarray, size: int) -> np.ndarray | None:
    stop = x.shape[1] // size * size
    if stop < 8 * size:
        return None
    frames = x[:, :stop]
    values, basis = np.linalg.eigh(frames @ frames.T / stop)
    if values[0] < max(1e-12, 0.01 * values[1]):
        return None
    color = basis * np.sqrt(values)
    white = np.linalg.solve(color, frames).reshape(2, -1, size)
    p = np.mean(white**2, axis=2)
    cross = 2 * np.mean(white[0] * white[1], axis=1)
    contrast = np.stack([p[0] - p[1], cross])
    power, axes = np.linalg.eigh(contrast @ contrast.T)
    # For two uncorrelated, fixed-position sources these covariance changes
    # share one axis. A third source or an edit generally breaks agreement.
    if power[-1] < 1e-8 or power[0] > 0.14 * power[-1]:
        return None
    angle = 0.5 * np.arctan2(axes[1, -1], axes[0, -1])
    u, v = np.cos(angle), np.sin(angle)
    columns = color @ np.array([[u, -v], [v, u]])
    if np.min(np.abs(columns[0])) < 1e-8:
        return None
    pos = np.sort(columns[1] / columns[0])
    return pos if pos[1] - pos[0] > 0.40 and np.max(np.abs(pos)) < 1.06 else None


def program_positions(
    mid: np.ndarray, side: np.ndarray, rate: int
) -> tuple[float, float] | None:
    if len(mid) < 2.5 * rate or len(mid) != len(side):
        return None
    # Estimate from bounded windows so changes are seen rather than averaged
    # away. Single-source windows are allowed only if they fit a known position.
    x = np.stack((mid, side)).astype(float)
    size = max(1, round(0.06 * rate))
    spans = np.array_split(x, max(2, int(np.ceil(len(mid) / (3.0 * rate)))), axis=1)
    positions = []
    solo = []
    for part in spans:
        z = _position_estimate(part, size)
        if z is not None:
            positions.append(z)
            continue
        energy = part[0] @ part[0]
        if energy < 1e-9:
            continue
        p = part[1] @ part[0] / energy
        if np.linalg.norm(part[1] - p * part[0]) > 0.08 * np.sqrt(energy):
            return None
        solo.append(p)
    if not positions:
        return None
    pos = np.median(positions, axis=0)
    if np.any(np.abs(np.stack(positions) - pos) > 0.10) or any(
        np.min(abs(pos - p)) > 0.10 for p in solo
    ):
        return None
    # Refine small finite-window biases with bins dominated by only one source.
    # Bound work for long programs, without making discontinuous FFT windows.
    probe = np.concatenate(
        [
            part[:, : min(size * 10, part.shape[1])]
            for part in spans[:: max(1, len(spans) // 24)]
        ],
        axis=1,
    )
    spec = stft(probe, nperseg=512, noverlap=384, axis=-1)[2][:, 3:130]
    m, y = spec
    weight = np.abs(m)
    mask = weight > max(1e-9, 0.002 * float(np.max(weight)))
    if not np.any(mask):
        return None
    ratio = y[mask] / m[mask]
    weight = weight[mask]
    for j, p in enumerate(pos):
        near = np.abs(ratio - p) < 0.09
        if np.sum(weight[near]) < 0.05 * np.sum(weight):
            return None
        val = ratio.real[near]
        ix = np.argsort(val)
        mass = np.cumsum(weight[near][ix])
        pos[j] = val[ix[np.searchsorted(mass, 0.5 * mass[-1])]]
    pair = float(pos[0]), float(pos[1])
    return pair if consistent_positions(spans, pair, rate) else None


def consistent_positions(
    spans: list[np.ndarray], pos: tuple[float, float], rate: int
) -> bool:
    # Averaged covariances can hide an edit between two loud passages. Reject
    # a third coherent direction even if it is present for only part of a clip.
    for part in spans:
        m, y = stft(part, nperseg=512, noverlap=384, axis=-1)[2][:, 3:130]
        for ms, ys in zip(
            np.array_split(m, max(1, round(part.shape[1] / (0.65 * rate))), axis=1),
            np.array_split(y, max(1, round(part.shape[1] / (0.65 * rate))), axis=1),
            strict=True,
        ):
            mass = np.abs(ms)
            use = mass > max(1e-9, 0.006 * float(np.max(mass)))
            if not np.any(use):
                continue
            ratios = ys[use] / ms[use]
            weights = mass[use]
            off = (np.minimum(abs(ratios - pos[0]), abs(ratios - pos[1])) > 0.12) & (
                abs(ratios.imag) < 0.035
            )
            hist, _ = np.histogram(
                ratios.real[off], np.linspace(-1.1, 1.1, 45), weights=weights[off]
            )
            if np.max(hist) > 0.11 * np.sum(weights):
                return False
    return True
