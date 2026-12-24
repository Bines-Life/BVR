"""核对现有 speech 是否被保住，并看保留的 guide 旁边有没有原本就存在的 residual 喵。"""

from __future__ import annotations

import numpy as np

from .fragment_evidence import complementary
from .residual_witness import explains_mixture


def _frames(x, width):
    """把一维波形按 `width` 切成 (帧数, width) 矩阵，尾部不足补零喵。"""
    return np.pad(x, (0, -len(x) % width)).reshape(-1, width)


def retains_fragments(pieces, rendered, rate):
    """检查重混后的 `rendered` 有没有把原片段里的字词削掉；有任一块被削超 1 dB 就返回 False 喵。"""
    original = np.sum(pieces, axis=0)
    if not complementary(pieces, original, rate):
        return False
    change = rendered - original
    width = round(0.32 * rate)
    # 用两个错开半帧的网格查，避免被切的字刚好落在帧边界上被漏掉
    for offset in (0, width // 2):
        delta = _frames(change[offset:], width)
        for piece in pieces:
            chunks = _frames(piece[offset:], width)
            power = (chunks**2).sum(axis=1)
            # 只检查能量显著的大块（高于最大值 2% 且不低于 1e-10）
            active = power > max(1e-10, 0.02 * power.max())
            # 别把藏在短片段里的旧字词删掉。任意活跃 tile 上，相干幅度的降低最多允许 1 dB。
            if np.any(
                (delta * chunks).sum(axis=1)[active]
                < (10 ** (-1 / 20) - 1) * power[active]
            ):
                return False
    return True


def anchored_fit(mix, old, new, narrow, wide, retained, rate):
    """判断新的分离能不能解释混音：能直接解释最好，否则只允许在保留组处缺音节喵。"""
    if explains_mixture(mix, new, rate):
        return True
    if not retained:
        return False
    width = round(0.32 * rate)
    rem = _frames(mix - new.sum(axis=0), width)
    previous = _frames(mix - old.sum(axis=0), width)
    power = (_frames(mix, width) ** 2).sum(axis=1)
    error, before = (rem**2).sum(axis=1), (previous**2).sum(axis=1)
    # 新残差总能量不能超过混音的 4%，也不能比旧残差更差
    if error.sum() > min(0.04 * power.sum(), before.sum()):
        return False
    # bad 标记残差相对混音超过 9% 的帧（混音功率有 1% 峰值的下限兜底）
    bad = error > 0.09 * np.maximum(power, 0.01 * power.max())
    if np.any(error[bad] > before[bad]):
        return False
    # 保留下来的单例本来就可能缺一个音节。这些没动过的声音必须由另外两个测量
    # 各自独立地解释对应时刻的有符号残差，绝不允许放出新的空洞。
    for source in (narrow, wide):
        diagnostic = new.copy()
        diagnostic[retained] = source[retained]
        if not explains_mixture(mix, diagnostic, rate):
            return False
        delta = _frames((source[retained] - new[retained]).sum(axis=0), width)
        if np.any(((rem[bad] - delta[bad]) ** 2).sum(axis=1) > 0.09 * error[bad]):
            return False
    return True
