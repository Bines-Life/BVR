"""说话人数未知时，靠的必须是稳定的波形，而不是分离器槽位碰巧稳定喵。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.decomposer.guide_coverage import accounted_speech, coverage
from bvr.decomposer.program_windows import independent_dialogue
from bvr.decomposer.shift_consensus import one_dominant_stream, stable_groups
from bvr.decomposer.solo_position import solo_positions
from bvr.decomposer.types import _SpeechCandidate


def track(x, slot, rate):
    """把一段波形包成 embedding 指向 `slot` 轴的 `_SpeechCandidate`。"""
    return _SpeechCandidate(
        x, ((0, len(x) / rate, 0.9),), np.eye(3)[slot], 0.9, ("test",)
    )


def test_reassembles_one_split_speaker_across_incompatible_slots():
    """同一个人被拆到不同槽位时，要能跨视图重新拼回一条。"""
    rate = 1000
    a, b = np.random.default_rng(90).normal(0, 0.08, (2, 10 * rate)).astype("float32")
    mix = a + b
    # 三个视图把 a、b 拆到不同槽位：a 拆成 0.41/0.59，b 拆成 0.6/0.4 或 0.52/0.48。
    views = [
        np.stack(g)
        for g in [
            (0.41 * a, b, 0.59 * a),
            (a, 0.6 * b, 0.4 * b),
            (0.52 * b, a, 0.48 * b),
        ]
    ]
    # 三个视图互不一致，所以 3 组和单一主导声流都不成立。
    assert not stable_groups(views, mix, 3, rate)
    assert not one_dominant_stream(views, mix)
    # 降到 2 组时正好拼成 (b, a)。
    pair = stable_groups(views, mix, 2, rate)[0]
    np.testing.assert_allclose(pair, (b, a), atol=1e-7)


def test_local_swap_vetoes_good_whole_track_correlations():
    """整轨相关性再好看，中间只要有一次局部对调也要一票否决。"""
    rate = 1000
    a, b, c = (
        np.random.default_rng(98).normal(0, 0.05, (3, 10 * rate)).astype("float32")
    )
    base = np.stack((a, b, c))
    # 只在第 1~1.4 秒把前两路对调，整体相关系数仍高于 0.9。
    changed = base.copy()
    changed[:2, rate : rate + 400] = base[[1, 0], rate : rate + 400]
    assert np.corrcoef(a, changed[0])[0, 1] > 0.9
    assert not stable_groups([base, changed, base], a + b + c, 3, rate)
    # 反过来，两个视图里 a 都是绝对主导、其余只是 0.01 倍或 0 的陪衬，才算单一声源。
    assert one_dominant_stream(
        [np.stack((a, 0.01 * a, 0 * a)), np.stack((0 * a, a, 0.01 * a))], a
    )


def test_mixed_guides_can_be_explained_but_neither_words_nor_song_may_disappear():
    """混合的 guides 能被解释就行，但台词和歌声一个都不能消失。"""
    r = 2000
    # 四路等长噪声：a、b 是要解释的语音，s 是歌声，bed 是背景。
    a, b, s, bed = (
        np.random.default_rng(99).normal(0, 0.1, (4, 4 * r)).astype("float32")
    )
    mixed = a + b
    pair = [track(a, 0, r), track(b, 1, r)]
    assert coverage(mixed, pair, s, bed, [(0, 4)], r)
    # 把 b 在第 2 秒之后硬砍掉，pair 就解释不了整段 mixed 了。
    assert not coverage(
        mixed[:],
        [pair[0], track(np.where(np.arange(len(b)) < 2 * r, b, 0), 1, r)],
        s,
        bed,
        [(0, 4)],
        r,
    )
    # 拿纯歌声 s 当输入，pair 里没有它的位置，自然不算解释成功。
    assert not coverage(s, pair, s, bed, [(0, 4)], r)
    # old_song=True 允许旧歌声 s 继续留在输入里；但若给定的歌声是零数组，就等于把歌声弄丢了，照拒。
    assert coverage(a + s, pair, s, bed, [(0, 4)], r, old_song=True)
    assert not coverage(a + s, pair, np.zeros_like(s), bed, [(0, 4)], r, old_song=True)


def test_solo_background_locates_a_fixed_talker_but_rejects_position_changes():
    """独唱背景段落能定出固定说话人的声像位置，但位置一挪就要拒绝。"""
    r = 8000
    a, b = np.random.default_rng(100).normal(0, 0.1, (2, 5 * r))
    # a 第 1 秒保持静音，留出 b 独唱的段落；side = 0.65a - 0.35b，期望解出 (-0.35, 0.65)。
    a[:r] = 0
    side = 0.65 * a - 0.35 * b
    np.testing.assert_allclose(
        solo_positions(a + b, side, r), (-0.35, 0.65), atol=0.035
    )
    # 第 3 秒之后再把 a 在 side 上的分量挪走 0.55，位置不再固定，返回 None。
    side[3 * r :] -= 0.55 * a[3 * r :]
    assert solo_positions(a + b, side, r) is None
    # 只有一路声源、分不出两个位置时也不接受。
    assert solo_positions(b, -0.35 * b, r) is None


def test_adjacent_blind_windows_follow_people_when_the_slot_numbers_swap(monkeypatch):
    """相邻盲分离窗口的槽位编号来回换时，拼回来的人还得是对的。"""
    r = 1000
    a, b = np.random.default_rng(135).normal(0, 0.05, (2, 18 * r)).astype("float32")
    x = a + b
    starts = {sample: i for i, sample in enumerate(x)}
    cfg = SimpleNamespace(
        sample_rate=r, config=DecompositionConfig(), _engine_config=EngineConfig()
    )
    seq = []

    def window(_, clip):
        """假 `independent_window`：按 clip 起点切出 a/b，偶数次调用故意把两路反序。"""
        i = starts[clip[0]]
        sl = slice(i, i + len(clip))
        seq.append(i)
        pair = [track(a[sl], 0, r), track(b[sl], 1, r)]
        return pair if len(seq) % 2 else pair[::-1]

    monkeypatch.setattr("bvr.decomposer.program_windows.independent_window", window)
    out = independent_dialogue(cfg, x)
    # 拼回来还是两条完整的 18 秒轨道，每条只带一个 0~18 秒的 clip。
    assert out is not None and len(out) == 2 and len(seq) > 1
    for z, src in zip(out, (a, b), strict=True):
        np.testing.assert_allclose(z.audio, src, atol=1e-7)
        assert z.clips == ((0, 18, 0.9),)

    def unverified_return(_, clip):
        """第二次调用只还 1 条轨道的假窗口，用来模拟未通过校验的返回。"""
        i = starts[clip[0]]
        sl = slice(i, i + len(clip))
        seq.append(i)
        pair = [track(a[sl], 0, r), track(b[sl], 1, r)]
        return pair[:1] if len(seq) == 2 else pair

    # 中途少了一路，说明这个窗口的分离没通过校验，整段结果都不可信，返回 None。
    seq.clear()
    monkeypatch.setattr(
        "bvr.decomposer.program_windows.independent_window", unverified_return
    )
    assert independent_dialogue(cfg, x) is None


def test_registered_voice_cannot_be_retained_by_moving_its_name_to_the_other_stem():
    """把已登记的名字挪到另一条 stem 上，可不算把这个人保留下来了。"""
    r = 1000
    a, b = np.random.default_rng(145).normal(0, 0.1, (2, 4 * r)).astype("float32")
    # 两条轨道分别登记为 left（a）和 right（b）。
    first, second = [
        replace(track(z, i, r), speaker_id=name)
        for i, (z, name) in enumerate(((a, "left"), (b, "right")))
    ]
    zero = np.zeros_like(a)
    # 两条轨道整体交换顺序、但各自带的名字仍跟着自己的波形，是允许的。
    assert accounted_speech([first, second], [second, first], zero, zero, r)
    # 名字原地不动、波形却换了主人，每条 guide 都找不到同名且对得上的 track，拒绝。
    assert not accounted_speech(
        [first, second],
        [replace(first, speaker_id="right"), replace(second, speaker_id="left")],
        zero,
        zero,
        r,
    )
