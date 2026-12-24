"""拿一段短话语去另一份 mix 里把所谓的说话人“检索”出来，以此校验它是不是本人喵。"""

import numpy as np

from ..audio import normalize_level
from .sung_evidence import correlation


def _reference(z, rate):
    """把音频归一化、尾部补 0.064 秒再循环平铺成 3 秒的 prompt。"""
    unit = np.pad(normalize_level(z), (0, round(0.064 * rate)))
    return np.resize(unit, 3 * rate)


def returns_to_speaker(engine, token, reader, singer):
    """用已知读者/歌手 prompt 标定阈值后做检索测试；有争议的词本身绝不放进测试混合里。"""
    rate = engine.sample_rate
    # reader 和 singer 参考都至少 0.72 秒才够循环出可用 prompt。
    if min(len(reader), len(singer)) < 0.72 * rate:
        return False
    q, a, b = [_reference(z, rate) for z in (token, reader, singer)]
    # 去掉两端 1/3 秒，避开平铺和提取的拼接边缘。
    mid = slice(rate // 3, 3 * rate - rate // 3)
    affinity = []

    def preference(prompt, test, rival):
        """以 `prompt` 提取 `test`，返回输出更接近 a 还是更接近 `rival` 的相关性差值。"""
        out = engine._extractor.extract(test, reference=prompt)[mid]
        return correlation(out, a[mid]) - correlation(out, rival[mid])

    # 两组错位/增益，模拟不同排列；`test` 里只有 reader 和 singer，不含 token。
    for offset, gain in [(0, 0.93), (round(0.37 * rate), 1.13)]:
        rival = np.roll(b, offset) * gain
        test = a + rival

        # 标定必须有效：reader 偏好为正、singer 偏好为负，否则这组排列不可信。
        pos, neg = preference(a, test, rival), preference(b, test, rival)
        if pos < 0.22 or neg > -0.22:
            return False
        # 归一化成 0~1 的 affinity，抵消不同排列下绝对分值差异。
        affinity.append((preference(q, test, rival) - neg) / (pos - neg))
    # 词整体要偏向 reader，而且即使在偏向竞争者的排列里也得能和歌手区分开。
    return min(affinity) > 0.20 and np.mean(affinity) > 0.55
