"""Independently measure the response to changed speaker levels and withheld voices."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles


def _align(groups: np.ndarray, raw: np.ndarray) -> np.ndarray | None:
    norms = np.linalg.norm
    corr = (groups @ raw.T) / np.maximum(
        1e-12, np.outer(norms(groups, axis=1), norms(raw, axis=1))
    )
    i, j = max(
        permutations(range(3), 2), key=lambda ij: min(corr[0, ij[0]], corr[1, ij[1]])
    )
    spare = 3 - i - j
    if (
        min(corr[0, i], corr[1, j]) < 0.90
        or max(abs(corr[0, j]), abs(corr[1, i])) > 0.18
        or norms(raw[spare]) > 0.16 * min(norms(raw[i]), norms(raw[j]))
    ):
        return None
    return raw[[i, j]]


def follows_gain(
    mix: np.ndarray, groups: np.ndarray, raw: np.ndarray, witness, rate: int
) -> bool:
    """Double each proposed speaker in turn. Only that speaker may follow the change."""
    base = _align(groups, raw)
    if base is None:
        return False
    for i in range(2):
        test = witness.separate(mix + groups[i])
        if test is None:
            return False
        # The third slot can pick up artifacts from a louder mixture. Check
        # its size relative to the mixture here and the local change below.
        norm = np.linalg.norm
        corr = (groups @ test.T) / np.maximum(
            1e-12, np.outer(norm(groups, axis=1), norm(test, axis=1))
        )
        order = max(
            permutations(range(3), 2),
            key=lambda ids: min(corr[j, k] for j, k in enumerate(ids)),
        )
        rival = 1 - i
        aligned = test[list(order)]
        if min(corr[j, k] for j, k in enumerate(order)) < 0.90 or norm(
            test[3 - sum(order)]
        ) > 0.10 * norm(mix + groups[i]):
            return False
        delta = aligned[i] - base[i]
        if (
            norm(delta - groups[i]) > 0.30 * norm(groups[i])
            or norm(aligned[rival] - base[rival]) > 0.20 * norm(base[rival])
            or np.any(
                disputed_tiles(
                    np.stack([delta, aligned[rival]]),
                    np.stack([groups[i], base[rival]]),
                    rate,
                )
            )
        ):
            return False
    return True


def survives_exclusions(mix, groups, full, witness, rate):
    """Make a slot available in turn; a fourth voice must not emerge beside a pair."""
    norm = np.linalg.norm
    width = round(0.32 * rate)

    def energy(x):
        return norm(np.pad(x, (0, -len(x) % width)).reshape(-1, width), axis=1)

    for i in range(3):
        live = [j for j in range(3) if j != i]
        pair = mix - groups[i]
        raw = witness.separate(pair)
        if raw is None:
            return False
        corr = (groups[live] @ raw.T) / np.maximum(
            1e-12, np.outer(norm(groups[live], axis=1), norm(raw, axis=1))
        )
        j, k = max(
            permutations(range(3), 2),
            key=lambda ids: min(corr[0, ids[0]], corr[1, ids[1]]),
        )
        spare = raw[3 - j - k]
        p = energy(pair)
        if (
            min(corr[0, j], corr[1, k]) < 0.90
            or max(abs(corr[1, j]), abs(corr[0, k])) > 0.18
            or norm(spare) > 0.10 * norm(pair)
            or np.any(energy(spare) > 0.30 * np.maximum(p, 0.1 * p.max()))
        ):
            return False
        aligned = raw[[j, k]]
        original = full[live]
        if np.any(
            norm(aligned - original, axis=1) > 0.30 * norm(original, axis=1)
        ) or np.any(disputed_tiles(original, aligned, rate)):
            return False
    return True
