"""聚类测试共用的小工具：算划分准确率、造带噪的合成 embedding 喵。"""

from __future__ import annotations

from itertools import permutations

import numpy as np


def _partition_accuracy(truth: np.ndarray, predicted: tuple[int, ...]) -> float:
    """把预测标签和真值做最优置换匹配后返回一致率；标签数对不上就直接 0。"""
    pred = np.asarray(predicted)
    truth_labels = sorted(set(truth.tolist()))
    pred_labels = sorted(set(pred.tolist()))
    # 簇的个数都不一样，那没什么好比的，连这个都不懂吗～
    if len(truth_labels) != len(pred_labels):
        return 0.0
    best = 0.0
    # 簇编号本身没有语义，枚举所有置换找最贴合真值的那种对应
    for assignment in permutations(pred_labels):
        mapping = dict(zip(truth_labels, assignment))
        mapped = np.asarray([mapping[item] for item in truth])
        best = max(best, float(np.mean(mapped == pred)))
    return best


def _synthetic_clusters(
    speakers: int, *, samples: int = 72, noise: float = 0.06
) -> tuple[np.ndarray, np.ndarray]:
    """生成 `speakers` 个可分的单位向量簇，返回归一化 embedding 矩阵和真值标签。"""
    # 固定种子让回归结果可复现，别问本喵为什么是这个数字
    rng = np.random.default_rng(20261216 + speakers)
    centers = rng.normal(size=(speakers, 64))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    truth = np.arange(samples) % speakers
    rng.shuffle(truth)
    matrix = centers[truth] + rng.normal(scale=noise, size=(samples, 64))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix.astype(np.float32), truth
