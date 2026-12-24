"""把每个已有 WAV 分配到独立估计出来的说话人上，安静的槽位也一样对待喵。"""

from __future__ import annotations

from itertools import permutations, product

import numpy as np


def partition(
    old: np.ndarray, witness: np.ndarray, count: int = 2
) -> tuple[int, ...] | None:
    """给 `old` 里每条轨找它在 `witness` 里的归属分组，返回标签元组；不唯一或不达标就 None 喵。"""
    n = len(old)
    # 只支持 2 或 3 个说话人、3～6 条旧轨，witness 路数也得在 [count, 3] 之间
    if count not in (2, 3) or not count < n <= 6 or not count <= len(witness) <= 3:
        return None
    # 用点积算重建代价，就不用为每种分组都真的把整段录音重建一遍。分组按首次出现顺序编号。
    gram, cross = old @ old.T, old @ witness.T
    powers = np.einsum("ij,ij->i", witness, witness)
    rows = np.arange(count)
    orders = np.array(list(permutations(range(len(witness)), count)))
    choices = []
    for suffix in product(range(count), repeat=n - 1):
        labels = (0, *suffix)
        # 要求 count 个组都至少出现一次，不然等于少了一个说话人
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
    # 任何一组的功率近乎为零，或者重建误差超过本组功率 16%，都说明分组不成立
    if np.any(power <= 1e-9) or np.any(errors > 0.16 * power):
        return None
    # 哪怕只挪走一个安静的碎片，重建也该变差。
    # 整体重命名是不花代价的，所以比较的是最少迁移能量。
    relabelings = np.array(list(permutations(range(count))))
    for other_cost, alternative, _, _ in choices[1:]:
        changed = np.array(best) != relabelings[:, alternative]
        moved = np.min(changed @ np.diag(gram))
        # 代价优势还不够抵消搬动这点能量的，就认为分组不唯一，作废
        if other_cost - cost <= 0.25 * moved:
            return None
    return best
