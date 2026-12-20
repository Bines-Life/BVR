"""Recover short solo cues independently of the order of a separator's outputs."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..audio import normalize_level


def observed_turns(engine, mix: np.ndarray, minimum: int) -> np.ndarray | None:
    diarizer, rate = engine._diarizer, engine.sample_rate
    if diarizer is None:
        return None
    views: list[np.ndarray] = []
    signal = normalize_level(mix)
    for offset in (0, round(0.8 * rate), round(1.5 * rate)):
        reading = diarizer.local_activity([signal], offset)
        if reading is None:
            return None
        labels, centers, hop = reading
        live = labels[0].T
        live = live[live.sum(1) * hop >= 0.18]
        if not minimum <= len(live) <= min(3, engine.config.max_speakers):
            return None
        masks = np.stack(
            [
                np.interp(np.arange(len(mix)), centers, row, left=0, right=0) > 0.5
                for row in live
            ]
        ).astype("float32")
        if views:
            if masks.shape != views[0].shape:
                return None
            intersect = views[0] @ masks.T
            union = views[0].sum(1)[:, None] + masks.sum(1) - intersect
            agreement = intersect / np.maximum(union, 1)
            i, j = linear_sum_assignment(-agreement)
            if agreement[i, j].min() < 0.67:
                return None
            masks = masks[j]
        views.append(masks)
    support = np.mean(views, axis=0)
    anchors = solo_masks(support)
    overlap = (support > 0.5).sum(0) >= 2
    if np.any(anchors.sum(1) < 0.32 * rate) or np.any(
        ((support > 0.5) & overlap).sum(1) < 0.32 * rate
    ):
        return None
    return support


def solo_masks(support):
    return (support == 1) & ((support > 0).sum(0) == 1)


def follow_cues(
    mix: np.ndarray, images: np.ndarray, anchors: np.ndarray, rate: int
) -> np.ndarray | None:
    if (
        images.ndim != 2
        or len(images) < len(anchors)
        or images.shape[1] != len(mix)
        or not np.isfinite(images).all()
    ):
        return None
    energy = float(mix @ mix)
    rows = []
    for mask in anchors:
        pos = np.flatnonzero(mask)
        cue = mix[pos]
        power = np.cumsum(cue.astype(float) ** 2)
        if not len(pos) or power[-1] < max(1e-9, 0.003 * energy):
            return None
        # Split by cumulative energy so one breath or long pause cannot serve as
        # an independent second cue. Each chronological piece has to be audible.
        cut = int(np.searchsorted(power, 0.5 * power[-1]))
        halves = []
        for idx in (pos[:cut], pos[cut:]):
            x = mix[idx]
            if (
                len(x) < 0.08 * rate
                or (x * x > 0.01 * np.max(cue * cue)).sum() < 0.018 * rate
            ):
                return None
            halves.append((images[:, idx] @ x) / max(1e-10, float(x @ x)))
        rows.append(halves)
    fits = np.stack(rows)
    i, j = linear_sum_assignment(-fits.mean(1))
    for k, slot in zip(i, j, strict=True):
        if (
            fits[k, :, slot].min() < 0.70
            or np.max(abs(np.delete(fits[k], slot, axis=1))) > 0.28
        ):
            return None
    return images[j]
