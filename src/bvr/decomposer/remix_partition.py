"""Assign every existing WAV to an independently estimated speaker, including quiet slots."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np


def partition(
    old: np.ndarray, witness: np.ndarray, count: int = 2
) -> tuple[int, ...] | None:
    n = len(old)
    if count not in (2, 3) or not count < n <= 6 or not count <= len(witness) <= 3:
        return None
    # Reconstruction costs from dot products avoid materializing an entire
    # recording for every proposed grouping. Number groups by first occurrence.
    gram, cross = old @ old.T, old @ witness.T
    powers = np.einsum("ij,ij->i", witness, witness)
    rows = np.arange(count)
    orders = np.array(list(permutations(range(len(witness)), count)))
    choices = []
    for suffix in product(range(count), repeat=n - 1):
        labels = (0, *suffix)
        if tuple(dict.fromkeys(labels)) != tuple(range(count)):
            continue
        masks = np.array(labels) == rows[:, None]
        group_power = (masks @ gram * masks).sum(axis=1)
        err = np.maximum(0, group_power[:, None] + powers - 2 * (masks @ cross))
        by_order = err[rows, orders]
        errors = by_order[by_order.sum(axis=1).argmin()]
        choices.append((float(errors.sum()), labels, errors, group_power))
    choices.sort(key=lambda row: row[0])
    cost, best, errors, power = choices[0]
    if np.any(power <= 1e-9) or np.any(errors > 0.16 * power):
        return None
    # Moving even one quiet fragment must make the reconstruction worse.
    # A relabeling is free: compare the least amount of reassigned energy.
    relabelings = np.array(list(permutations(range(count))))
    for other_cost, alternative, _, _ in choices[1:]:
        changed = np.array(best) != relabelings[:, alternative]
        moved = np.min(changed @ np.diag(gram))
        if other_cost - cost <= 0.25 * moved:
            return None
    return best
