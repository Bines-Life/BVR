from __future__ import annotations

from itertools import permutations

import numpy as np


def _partition_accuracy(truth: np.ndarray, predicted: tuple[int, ...]) -> float:
    pred = np.asarray(predicted)
    truth_labels = sorted(set(truth.tolist()))
    pred_labels = sorted(set(pred.tolist()))
    if len(truth_labels) != len(pred_labels):
        return 0.0
    best = 0.0
    for assignment in permutations(pred_labels):
        mapping = dict(zip(truth_labels, assignment))
        mapped = np.asarray([mapping[item] for item in truth])
        best = max(best, float(np.mean(mapped == pred)))
    return best


def _synthetic_clusters(
    speakers: int, *, samples: int = 72, noise: float = 0.06
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261216 + speakers)
    centers = rng.normal(size=(speakers, 64))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    truth = np.arange(samples) % speakers
    rng.shuffle(truth)
    matrix = centers[truth] + rng.normal(scale=noise, size=(samples, 64))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float32), truth
