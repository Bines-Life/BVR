"""保护说唱片段、说话人身份和可叠加的重建关系喵，别把歌词和说话人搞丢了。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.decomposer.audio_ops import _fade_regions
from bvr.decomposer.program_positions import program_positions
from bvr.decomposer.program_windows import guided_dialogue
from bvr.decomposer.sung_transfer import transfer_sung_tracks
from bvr.decomposer.types import _MusicFirstState, _SpeechCandidate


def track(x, k, rate):
    """把一段波形包成带单位声纹向量的候选轨，用第 k 个基向量区分说话人。"""
    return _SpeechCandidate(
        x.copy(), ((0, len(x) / rate, 0.9),), np.eye(2)[k], 0.9, ("test",)
    )


def test_transfers_only_the_sung_part_of_a_track_and_keeps_existing_song(monkeypatch):
    """只搬走轨道里的演唱部分，原有伴奏要留着，已注册身份的轨道碰都不碰喵。"""
    rate = 1000
    n = 12 * rate
    a, b, bed, previous = (
        np.random.default_rng(71).normal(0, 0.04, (4, n)).astype("float32")
    )
    tracks = [track(a, 0, rate), track(b, 1, rate)]
    state = _MusicFirstState(
        previous,
        bed,
        ((9, 10),),
        ((0, 5), (9, 10)),
        (),
        (),
        0.8,
        0.9,
        0.0,
        "turn_grouping",
        2,
        ("spleeter",),
    )
    engine = SimpleNamespace(
        config=DecompositionConfig(),
        _music_first_state=state,
        sample_rate=rate,
        _semantic=object(),
        _music=SimpleNamespace(separate=lambda x, rate: (a[: len(x)], bed[: len(x)])),
    )
    # 用近似比较来确定“演唱置信度”：只有和源 a 对得上时才给 0.9，其他一律 0。
    monkeypatch.setattr(
        "bvr.decomposer.sung_transfer.sung_confidence",
        lambda _, z: 0.9 if np.allclose(z, a[: len(z)]) else 0.0,
    )
    monkeypatch.setattr(
        "bvr.decomposer.sung_transfer.scores",
        lambda *_: {"speech": 0.98, "music": 0.98},
    )
    known = replace(tracks[0], speaker_id="registered")
    # 已认证身份的轨道原样返回，引用都不带变的。
    assert transfer_sung_tracks(engine, [known, tracks[1]], bed)[0] is known
    out = transfer_sung_tracks(engine, tracks, bed)
    assert len(out) == 2 and out[1] is tracks[1]
    old = _fade_regions(previous, rate, [(9, 10)], fade_ms=engine.config.fade_ms)
    new = engine._music_first_state.singing_rendered
    # 更新后的状态和渲染增量都要和预期完全一致，音频加回去还得等于原值。
    assert engine._music_first_state.vocal_music_intervals == ((0, 5), (9, 10))
    np.testing.assert_array_equal(out[0].audio[5 * rate :], a[5 * rate :])
    np.testing.assert_array_equal(new[5 * rate :], old[5 * rate :])
    np.testing.assert_allclose(out[0].audio + new, a + old, atol=1e-7)
    assert not np.any(out[0].audio[: 4 * rate])
    np.testing.assert_array_equal(tracks[0].audio, a)


def test_adjacent_blocks_keep_global_slots_or_reject_identity_change(monkeypatch):
    """相邻窗口要保住全局槽位顺序，顺序前后矛盾时整段拒绝返回喵。"""
    rate = 1000
    n = 15 * rate
    a, b = np.random.default_rng(32).normal(0, 0.1, (2, n)).astype("float32")
    guides = [track(a, 0, rate), track(b, 1, rate)]
    engine = SimpleNamespace(sample_rate=rate, _engine_config=EngineConfig())
    calls = []

    def window(_, x, local):
        """模拟逐块引导分离：偶数次调用把槽位顺序倒过来，看外层能不能对齐。"""
        calls.append(len(x))
        pair = {i: track(g.audio, i, rate) for i, g in enumerate(local)}
        return pair if len(calls) % 2 else dict(reversed(pair.items()))

    monkeypatch.setattr("bvr.decomposer.program_windows.guided_window", window)
    out = guided_dialogue(engine, a + b, guides)
    assert len(calls) > 1 and max(calls) <= rate * 8 and len(out) == 2
    for c, src in zip(out, (a, b), strict=True):
        np.testing.assert_allclose(c.audio, src, atol=1e-7)
        assert c.clips == ((0, 15, 0.9),)

    def swap(_, x, local):
        """每次调用都换一次槽位归属，这种前后矛盾的模型输出必须被拒喵。"""
        calls.append(len(x))
        return {
            i: track(g.audio, i if len(calls) % 2 else 1 - i, rate)
            for i, g in enumerate(local)
        }

    monkeypatch.setattr("bvr.decomposer.program_windows.guided_window", swap)
    assert guided_dialogue(engine, a + b, guides) is None


def test_stereo_program_rejects_a_moving_source_or_identical_channels():
    """声像位置稳定才算证据，源在动或者左右声道一样都得判无效喵。"""
    r = 16000
    t = np.arange(5 * r) / r
    gen = np.random.default_rng(128)
    a, b = gen.normal(0, 0.08, (2, len(t))) * np.stack(
        [0.03 + np.sin(2 * t) ** 8, 0.05 + np.cos(3 * t) ** 8]
    )
    mid = a + b
    side = 0.65 * a - 0.45 * b
    np.testing.assert_allclose(
        program_positions(mid, side, r), [-0.45, 0.65], atol=0.07
    )
    # 侧声道全零说明两声道相同，解不出声像位置。
    assert program_positions(mid, np.zeros_like(mid), r) is None
    # 后半段声像系数被换掉，说明声源在动，同样拒绝。
    side[2 * r :] = -0.7 * a[2 * r :] + 0.85 * b[2 * r :]
    assert program_positions(mid, side, r) is None


def test_uncertain_singing_cannot_erase_a_second_speaker_or_a_spoken_phrase():
    """拿不准的演唱判定不能把第二个说话人或者已经说出来的词给抹掉喵。"""
    from bvr.decomposer.program_guides import all_guides_retained

    rate = 1000
    a, b, v = np.random.default_rng(44).normal(0, 0.1, (3, 6 * rate)).astype("float32")
    first, second = track(a, 0, rate), track(b, 1, rate)
    guides = [first, second]
    # 交换顺序但内容都在，算保留；少了一条就不算。
    assert all_guides_retained(guides, [second, first], v, rate)
    assert not all_guides_retained(guides, [first], v, rate)
    damaged = first.audio.copy()
    damaged[1500:3000] = 0
    assert not all_guides_retained(
        guides, [replace(first, audio=damaged), second], v, rate
    )
