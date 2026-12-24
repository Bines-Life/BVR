"""未知人数重叠测试用到的场景：生僻句子、同一朗读者连读两遍，以及同步/错开说话喵。"""

from __future__ import annotations

import numpy as np
from echo_scenes import align, delay, wet
from scipy.signal import fftconvolve
from stereo_dialogue import RATE, voice


def activity_cases(src, rir):
    """逐个产出 `(名称, 混音, 参考轨列表)` 的场景，覆盖单反射、同朗读者连读、双人同步等情形喵。"""
    # 五段朗读各按 4 秒截断：a/b/c 是三位说话人，take1/take2 是同一朗读者的两次录音。
    a, b, c, take1, take2 = [
        voice(src, name, 0, gain)[: 4 * RATE]
        for name, gain in [
            ("7176-92135-0009.flac", 0.060),
            ("8455-210777-0023.flac", 0.048),
            ("6829-68769-0002.flac", 0.052),
            ("6930-81414-0005.flac", 0.060),
            ("6930-81414-0006.flac", 0.048),
        ]
    ]
    # 一对固定反射抽头；`first`/`second` 用来构造两位同步说话人的参考。
    taps = [(0.073, -0.34), (0.191, 0.22)]
    first, second = align([a, delay(b, 0.36)])
    turns = delay(b, len(a) / RATE + 0.28)
    for name, refs in [
        ("single-reflections", [wet(c, taps)]),
        ("same-reader-double-take", [sum(align([take1, delay(take2, 0.35)]))]),
        ("two-synchronous", [a, b]),
        (
            "two-quiet-phrase",
            [wet(a, taps), wet(delay(0.42 * c[: 2 * RATE], 0.95), taps)],
        ),
        ("three-overlap", [a, delay(b, 0.36), delay(c, 0.72)]),
        ("two-recorded-room", [fftconvolve(z, rir) for z in (first, second)]),
        ("two-alternating", [wet(a, taps), wet(turns, taps)]),
        ("two-across-windows", [np.tile(first, 3), np.tile(second, 3)]),
    ]:
        # 每个场景的参考都先对齐到同一长度，再相加得到混音喵。
        refs = align(refs)
        yield name, sum(refs), refs
