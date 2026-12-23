import numpy as np

from bvr.decomposer.cinematic_projection import checked_part


def test_move_uses_only_the_singer_on_the_bus_and_requires_support_in_both_halves():
    rng = np.random.default_rng(49)
    t = np.arange(48000) / 16000
    singer = (
        np.sin(2 * np.pi * (250 * t + 14 * t**2)) + 0.4 * np.sin(2 * np.pi * 980 * t)
    ).astype("float32")
    talker = np.sin(2 * np.pi * (150 * t + 7 * t**2)).astype("float32")
    other_view = singer + 0.1 * rng.standard_normal(len(t)).astype("float32")
    part = checked_part(talker + 0.4 * singer, singer, other_view, talker)
    assert part is not None
    voice, song = np.linalg.lstsq(np.stack((talker, singer), 1), part, rcond=None)[0]
    assert abs(voice) < 0.015 and 0.35 < song < 0.45
    assert checked_part(talker, singer, other_view, talker) is None
    assert checked_part(-singer, singer, other_view, talker) is None
    one_half = 0.4 * singer
    one_half[len(t) // 2 :] = 0
    assert checked_part(one_half, singer, other_view, talker) is None
