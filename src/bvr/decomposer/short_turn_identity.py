"""对缺失的音节和它疑似的主人做双向检索验证喵。只有两个方向都说得通，才承认这段音频属于该说话人。"""

from itertools import pairwise

import numpy as np

from .soundtrack_word_identity import _reference
from .sung_evidence import correlation


def _preference(engine, prompt, mixture, a, b):
    """用 `prompt` 从 `mixture` 里提取目标，返回结果更贴近 `a` 还是 `b` 的相关系数差值喵。"""
    r = engine.sample_rate
    # 掐掉首尾各 1/3 秒，避开提取器在边界处的冷启动和淡出。
    core = slice(r // 3, -r // 3)
    y = engine._extractor.extract(mixture, reference=prompt)[core]
    return correlation(y, a[core]) - correlation(y, b[core])


def _retrieves(engine, unknown, reference, rival, gain):
    """检验 `unknown` 能否像 `reference` 一样把 `reference` 从竞争混合里检索出来喵。"""
    mixture = reference + rival * gain

    def test(z):
        """以 `z` 为 prompt 提取一次，返回它对 `reference` 相对 `rival` 的偏好分喵。"""
        return _preference(engine, z, mixture, reference, rival)

    yes, no = test(reference), test(rival)
    # 正样本得分要够高、负样本要够低，否则这次实验本身就不成立。
    if yes < 0.22 or no > -0.22:
        return False
    measured = test(unknown)
    # 未知片段的得分不仅要过线，还得达到正负样本差距的 78% 以上。
    return measured > 0.22 and measured - no >= 0.78 * (yes - no)


def reciprocal_owner(engine, candidate, anchors, rivals):
    """只在测试混合里用孤立参考音频，它们绝不会进入导出的成品喵。双向都通过才确认归属。"""
    rate = engine.sample_rate
    ref = lambda z: _reference(z, rate)
    owner, query = ref(np.concatenate(anchors)), ref(candidate)
    # 谁声音大就偏向谁的分离器，用自家 prompt 也能过关。所以要正反两种角色都测，
    # 而且两个方向都得给出校准过的相反答案喵。
    for i, other in enumerate(rivals):
        # 每个竞争者对参考做不同偏移，避免它们与参考原本的相位对齐碰巧加分。
        foil = np.roll(ref(other), round((0.20 + 0.17 * i) * rate))
        if not (
            _retrieves(engine, query, owner, foil, 0.85)
            and _retrieves(engine, owner, query, foil, 1.15)
        ):
            return False
    # 如果候选的 prompt 和已知 anchor 的 prompt 在直接竞争里都能分清各自的流，
    # 那就不能用“同属一人”来解释，归属也就不成立喵。
    anchor = ref(anchors[0])
    holdout = ref(anchors[-1])
    mix = anchor + query
    p = _preference(engine, query, mix, query, anchor)
    others = [_preference(engine, z, mix, query, anchor) for z in (anchor, holdout)]
    return p - min(others) < 0.38


def owned_fragments(engine, wave, anchors, rivals):
    """把音频切成若干小片逐片复核归属，返回仍被确认拥有的 `(起点, 终点)` 采样区间喵。"""
    # 后面的插话不能继承词头那个说话人的身份，所以整段通过之后还要再拆细查。
    # 按不足一个音节的小块验证真正要导出的内容，包括最后那截尾巴。
    edges = np.linspace(
        0,
        len(wave),
        max(2, int(np.ceil(len(wave) / (0.18 * engine.sample_rate)))) + 1,
        dtype=int,
    )
    pieces = []
    for lo, hi in pairwise(edges):
        part = wave[lo:hi]
        # 能量不到整段 5% 的碎片没有判别价值，直接跳过。
        if np.linalg.norm(part) > 0.05 * np.linalg.norm(wave) and reciprocal_owner(
            engine, part, anchors, rivals
        ):
            pieces.append((int(lo), int(hi)))
    return pieces
