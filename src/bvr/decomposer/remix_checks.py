"""独立测量改动说话人电平、抽掉某一路之后分离响应的变化喵。"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .shift_consensus import disputed_tiles


def _align(groups: np.ndarray, raw: np.ndarray) -> np.ndarray | None:
    """把两路已知分组对齐到三路 `raw` 里最像的两条，对不上返回 None 喵。"""
    norms = np.linalg.norm
    corr = (groups @ raw.T) / np.maximum(
        1e-12, np.outer(norms(groups, axis=1), norms(raw, axis=1))
    )
    # 挑一个排列让两路里较差的那路也尽量高
    i, j = max(
        permutations(range(3), 2), key=lambda ij: min(corr[0, ij[0]], corr[1, ij[1]])
    )
    spare = 3 - i - j
    # 自身相关要 >= 0.90，交叉串扰 <= 0.18，而且空出来的第三路能量不能太大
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
    """轮流把每个候选说话人播放两遍，只有对应那一路该跟着变，变了才算通过喵。"""
    base = _align(groups, raw)
    if base is None:
        return False
    for i in range(2):
        test = witness.separate(mix + groups[i])
        if test is None:
            return False
        # 第三路槽位可能因混音变响而捡到伪影，所以这里先查它相对混音的大小，
        # 下面再查局部变化。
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
        # 对齐以后匹配度要 >= 0.90，多余槽位能量不能超过增强后混音的 10%
        if min(corr[j, k] for j, k in enumerate(order)) < 0.90 or norm(
            test[3 - sum(order)]
        ) > 0.10 * norm(mix + groups[i]):
            return False
        delta = aligned[i] - base[i]
        # 增量要贴近被加进去的那一路（误差 <= 30%），竞争路变化 <= 20%，
        # 而且局部 tile 上不许出现分歧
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
    """轮流空出一个槽位再分离，剩下两人旁边不该冒出第四个声音喵。"""
    norm = np.linalg.norm
    # 按 0.32 秒一块算局部能量，块长太短会被瞬时波动干扰
    width = round(0.32 * rate)

    def energy(x):
        """按 `width` 分块算每块的能量（L2 范数），末尾不足一块补零喵。"""
        return norm(np.pad(x, (0, -len(x) % width)).reshape(-1, width), axis=1)

    for i in range(3):
        live = [j for j in range(3) if j != i]
        # 从混音里扣掉第 i 路，只留两个人给模型分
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
        # 两路对齐要够好、串扰够小，空槽总能量 <= 混音 10%，
        # 且任一 0.32 秒块的能量不能超过该块混音的 30%（相对 0.1 倍峰值兜底）
        if (
            min(corr[0, j], corr[1, k]) < 0.90
            or max(abs(corr[1, j]), abs(corr[0, k])) > 0.18
            or norm(spare) > 0.10 * norm(pair)
            or np.any(energy(spare) > 0.30 * np.maximum(p, 0.1 * p.max()))
        ):
            return False
        aligned = raw[[j, k]]
        original = full[live]
        # 完整分离里这两路和扣掉一路后的结果要一致：波形偏差 <= 30% 且无 tile 分歧
        if np.any(
            norm(aligned - original, axis=1) > 0.30 * norm(original, axis=1)
        ) or np.any(disputed_tiles(original, aligned, rate)):
            return False
    return True
