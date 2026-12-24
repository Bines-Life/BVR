"""用输入里已知的双人 remix 来给相邻引用消歧喵。"""

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def confirms_neighbor(engine, target, leader, rival):
    """把候选与对手拼成合成 mix 做提取测试，判断 `target` 是否稳定更贴近 `leader` 而非 `rival`。"""
    r = engine.sample_rate
    if engine._extractor is None:
        return False
    # 至少要有 0.65 秒可用，否则窗口取不出来，直接判否。
    width = min(len(leader), len(rival), round(1.6 * r))
    if width < 0.65 * r:
        return False

    def excerpt(z):
        """在信号里找 1.6 秒内能量最集中的一段，并做电平归一化。"""
        hop = 80
        power = np.convolve(z[::hop] ** 2, np.ones(max(1, width // hop)), mode="valid")
        # argmax 落在末尾时窗口可能越界，用 `len(z) - width` 夹住起点。
        i = min(int(np.argmax(power)) * hop, len(z) - width)
        return normalize_level(z[i : i + width])

    a, b = map(excerpt, (leader, rival))

    def prompt(z):
        """把参考切成约 3.2 秒的循环 prompt，尾部补 0.08 秒静音避免循环接缝爆音。"""
        part = np.pad(z, (0, round(0.08 * r)))
        return normalize_level(np.tile(part, int(np.ceil(3.2 * r / len(part)))))

    # 两边摘录太像就分不出来，没有消歧意义。
    if abs(correlation(a, b)) > 0.20:
        return False
    opposite = False
    # 两组错位/增益组合：一组原样叠加，一组滚动 0.22 秒并放大到 1.22 倍，模拟不同混音位置。
    for shift, gain in [(0, 1.0), (round(0.22 * r), 1.22)]:
        other = np.roll(b, shift) * gain
        tiled = np.tile(a + other, max(5, int(np.ceil(4 * r / width))))

        def margin(ref, tiled, other):
            """用 `ref` 作 prompt 去提取混合，计算输出更接近 `ref` 还是更接近干扰源的分差。"""
            # 截取 [width, 4*width) 段避开前导瞬态，再和循环拼接的参考比相关。
            result = engine._extractor.extract(tiled, reference=prompt(ref))[
                width : 4 * width
            ]
            return correlation(result, np.tile(a, 3)) - correlation(
                result, np.tile(other, 3)
            )

        target_score = margin(target, tiled, other)
        rival_score = margin(b, tiled, other)
        # 目标自身分差至少要 0.06，且领先对手至少 0.20，不然不认。
        if target_score < 0.06 or target_score - rival_score < 0.20:
            return False
        # 在至少一组组合里，对手必须明显被排到负分才算反向证据成立。
        opposite |= rival_score < -0.15
    return opposite
