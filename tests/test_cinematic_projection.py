"""校验 `checked_part` 只保留总线上的歌手分量，并且要求前后两半段都有支撑喵。"""

import numpy as np

from bvr.decomposer.cinematic_projection import checked_part


def test_move_uses_only_the_singer_on_the_bus_and_requires_support_in_both_halves():
    """验证提取出的段只剩歌手、振幅对得上，纯说话、反相或只覆盖半段的一律拒收。"""
    rng = np.random.default_rng(49)
    t = np.arange(48000) / 16000
    # 频率随时间线性上滑的正弦波当歌手，叠一点 980 Hz 泛音模拟音色。
    singer = (
        np.sin(2 * np.pi * (250 * t + 14 * t**2)) + 0.4 * np.sin(2 * np.pi * 980 * t)
    ).astype("float32")
    talker = np.sin(2 * np.pi * (150 * t + 7 * t**2)).astype("float32")
    # 另一路视图只是歌手加噪声，用来提供参考支撑。
    other_view = singer + 0.1 * rng.standard_normal(len(t)).astype("float32")
    # 混音里歌手系数是 0.4，提取后做最小二乘拟合应还原出这个比例。
    part = checked_part(talker + 0.4 * singer, singer, other_view, talker)
    assert part is not None
    voice, song = np.linalg.lstsq(np.stack((talker, singer), 1), part, rcond=None)[0]
    assert abs(voice) < 0.015 and 0.35 < song < 0.45
    # 纯说话不含歌手、反相歌手、以及只有前半段有声的片段都该被拒掉。
    assert checked_part(talker, singer, other_view, talker) is None
    assert checked_part(-singer, singer, other_view, talker) is None
    one_half = 0.4 * singer
    one_half[len(t) // 2 :] = 0
    assert checked_part(one_half, singer, other_view, talker) is None
