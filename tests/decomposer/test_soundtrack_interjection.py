"""插话提示只是关于说话人的证据，绝不能当成新词的来源喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.soundtrack_interjection import _bursts, _proposal, _view


def test_rejecting_one_burst_keeps_another_and_conserves_the_song(monkeypatch):
    """两条参考声纹否决第一段爆发、认领第二段时，只搬走被认领的那段并保持总能量守恒。"""
    from bvr.decomposer import interjection_identity as identity
    from bvr.decomposer.soundtrack_interjection import transfer_interjection
    from bvr.decomposer.types import _SpeechCandidate

    sr = 1000
    engine = SimpleNamespace(sample_rate=sr)
    word = np.zeros(sr, np.float32)
    # 两个爆发区间给不同幅值：正的 0.25 会被第一条参考拒掉，负的 -0.125 会被第二条认领。
    word[100:300], word[600:800] = 0.25, -0.125
    # 两条参考声纹都会否决第一段爆发，第二条参考会认出第二段爆发；被拒的片段和它的音频都不能进入 speech。
    monkeypatch.setattr(
        identity, "distinct_from_reader", lambda _, y, q: y[0] > 0 or q == 1
    )
    spans = identity.keep_reader_bursts(engine, word, [(0.1, 0.3), (0.6, 0.8)], [1, 2])
    silence = np.zeros(3 * sr, np.float32)
    track = _SpeechCandidate(silence, (), np.zeros(0), 0.8, ())
    song = np.full_like(silence, 0.5)
    new, moved = transfer_interjection(track, song, word, sr, 2 * sr, spans, sr)
    # 只有第二段被搬过去，目标轨前半段必须全是静音。
    assert moved == [(1.6, 1.8)] and not np.any(new.audio[:1600])
    np.testing.assert_array_equal(new.audio[1600:1800], -0.125)
    # 搬走之后 song + 新轨仍等于原始 0.5，说明没凭空多出或丢掉能量。
    np.testing.assert_array_equal(song + new.audio, 0.5)


def test_reference_cannot_leak_into_a_silent_center():
    """再响的相关参考也不能把内容漏进中间那段本应安静的区间。"""
    rng = np.random.default_rng(21)
    rate, flank, width = 16000, 16800, 14400
    cue = rng.normal(0, 0.08, rate).astype("float32")
    source = np.zeros(2 * flank + width, "float32")
    source[:flank] = rng.normal(0, 0.02, flank)
    source[-flank:] = rng.normal(0, 0.02, flank)

    # 恒等分离器会原样吐出喂进去的东西，用它检查两侧送进模型的内容；两个视角下中间都没被 cue 污染喵。
    def separate(x):
        """恒等分离器：把喂进来的两路内容原样返回，顺便断言两侧确实被送进来了喵。"""
        np.testing.assert_array_equal(x[flank:-flank], source[flank:-flank])
        assert np.linalg.norm(x[:flank] - source[:flank]) > 0.1
        return np.stack((x, np.zeros_like(x)))

    for second in (False, True):
        result = _view(
            SimpleNamespace(separate=separate), source, cue, flank, width, second
        )
        assert result is not None and not result.any()


def test_overlapping_context_never_reuses_the_disputed_utterance():
    """有争议的那句话如果和所有可用上下文窗口都重叠，就直接放弃提议，不调用分离器。"""
    def fail(_):
        """只要被调用就直接失败的分离器，保证不会误用有争议的上下文喵。"""
        raise AssertionError("the cue overlaps every available context window")

    sep = SimpleNamespace(separate=fail)
    engine = SimpleNamespace(sample_rate=16000, _pair_separator=sep, _wideband=sep)
    samples = np.ones(5 * 16000, dtype="float32")
    assert not _proposal(
        engine, samples, samples[:16000], 20000, 40000, 19000, 41000
    ).any()


def test_quiet_consonants_connect_to_a_short_burst_but_singing_is_not_a_burst():
    """低能量的辅音段能连到短爆发上，但持续的歌声和削半幅值都不算一次爆发喵。"""
    rate = 16000
    t = np.arange(2 * rate) / rate
    source = (0.08 * np.sin(2 * np.pi * 360 * t)).astype("float32")
    # 0.6~0.85 秒强、0.54~0.94 秒弱，模拟一个短促的辅音加元音爆发。
    y = source * np.where(
        (t >= 0.6) & (t < 0.85), 0.8, np.where((t >= 0.54) & (t < 0.94), 0.12, 0.02)
    )
    ((lo, hi),) = _bursts(y, source, rate)
    assert 0.50 <= lo <= 0.55 and 0.93 <= hi <= 0.98
    # 极性翻转的版本和整段削弱的版本都不该被判成插话爆发。
    assert not _bursts(-y, source, rate)
    assert not _bursts(0.8 * source, source, rate)
