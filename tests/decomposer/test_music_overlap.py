"""验证带局部通道互换和受保护歌声音频的时间线上，编辑结果靠不靠谱喵。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.audio import MasterAudio
from bvr.decomposer.music_overlap import recover_music_overlap
from bvr.decomposer.music_overlap_evidence import MusicPair
from bvr.decomposer.music_overlap_tracks import assign_pair
from bvr.decomposer.types import _MusicFirstState, _SpeechCandidate


def candidate(audio, vector, rate, identity=None):
    """把一段波形包成带单个 0.9 置信度 clip 的 `_SpeechCandidate`，方便造假候选。"""
    return _SpeechCandidate(
        audio.copy(),
        ((0, len(audio) / rate, 0.9),),
        np.array(vector),
        0.9,
        ("test",),
        speaker_id=identity,
    )


def test_reversed_outputs_stay_on_the_same_track_and_song_samples_survive(monkeypatch):
    """分离器反序输出时也要落在同一条 track 上，受保护的歌声采样一个都不能少。"""
    rate = 1000
    # 四路合成：a、b、bed 和 song；song 只在 16~19 秒之外响，前后都是静音。
    a, b, bed, song = (
        np.random.default_rng(15).normal(0, 0.05, (4, 24 * rate)).astype("float32")
    )
    song[: 16 * rate] = 0
    song[19 * rate :] = 0
    mix = a + b + bed + song
    # 只有前 16 秒可以编辑；最后 5 秒虽然会尝试但会被拒绝，它们的波形和受保护的歌声都得原样留住。
    original = candidate(a + 0.5 * b, [1, 0], rate, "A")
    residual = mix - original.audio - song
    # 手工拼的 `_MusicFirstState`：vocal_music_intervals 是 (16, 19)，music_intervals 是 (0, 24)。
    state = _MusicFirstState(
        a + b + song,
        bed + 0.1 * b,
        ((16, 19),),
        ((0, 24),),
        (),
        (),
        1.0,
        1.0,
        0.0,
        "turn_grouping",
        1,
        (),
        speech_intervals=((0, 24),),
    )
    engine = SimpleNamespace(
        sample_rate=rate,
        config=DecompositionConfig(),
        _engine_config=EngineConfig(),
        _music_first_state=state,
        _semantic=object(),
        _blind_separator=object(),
    )
    seen = []

    def separate(engine, local, side, vocals, guide):
        """打桩的 `verified_music_pair`：记录传入的局部区间，19 秒之后直接返回 None。"""
        start = (local.ctypes.data - mix.ctypes.data) // mix.itemsize
        end = start + len(local)
        seen.append((start / rate, end / rate))
        if start >= 19 * rate:
            return None
        p = [
            candidate(a[start:end], [1, 0], rate, "A"),
            candidate(b[start:end], [0, 1], rate, "B"),
        ]
        # 非首个窗口故意把两路输出反序，逼上层靠波形而不是槽位认人。
        return MusicPair(p if start == 0 else p[::-1], bed[start:end], False)

    monkeypatch.setattr("bvr.decomposer.music_overlap.verified_music_pair", separate)
    tracks, bg = recover_music_overlap(
        engine, MasterAudio(mix[:, None], rate), mix, 1.0, [original], residual
    )
    # 窗口依次是 0~9、7~16、19~24 秒；19 秒之后那个已被拒绝，不产生轨道。
    assert seen == [(0, 9), (7, 16), (19, 24)]
    assert [c.speaker_id for c in tracks] == ["A", "B"]
    assert engine._music_first_state.verified_overlap_intervals == ((0, 16),)
    for c, target in zip(tracks, (a, b), strict=True):
        # 16 秒减去一点 fade 边界的部分，必须和真实 a、b 对齐。
        sl = slice(0, round(15.98 * rate))
        np.testing.assert_allclose(c.audio[sl], target[sl], atol=1e-7)
    # 16 秒之后回到原 track 和原 residual，A 保持原样，B 归零。
    np.testing.assert_array_equal(
        tracks[0].audio[16 * rate :], original.audio[16 * rate :]
    )
    assert not np.any(tracks[1].audio[16 * rate :])
    np.testing.assert_array_equal(bg[16 * rate :], residual[16 * rate :])
    # 最终 A + B + bg + song 要严格还原 mix，B 的 clip 只覆盖 0~16 秒。
    np.testing.assert_allclose(
        tracks[0].audio + tracks[1].audio + bg + song, mix, atol=1e-7
    )
    assert tracks[1].clips == ((0, 16, 0.9),)
    assert engine._music_first_state.overlap_residual_ratio > 0.1


def test_local_replacement_cannot_relabel_a_registered_speaker():
    """局部替换不能把已登记的说话人名字挪到另一条 stem 上。"""
    rate = 1000
    a, b = np.random.default_rng(238).normal(size=(2, 2 * rate)).astype("float32")
    # pair 里 a 已登记为 A、b 已登记为 B。
    pair = [candidate(a, [1, 0], rate, "A"), candidate(b, [0, 1], rate, "B")]
    engine = SimpleNamespace(
        sample_rate=rate, config=DecompositionConfig(), _engine_config=EngineConfig()
    )
    # 新旧结果只是整体反序，按波形对得上，映射成 (1, 0)。
    assert assign_pair(engine, pair, pair[::-1], {}, 0, len(a), 0) == (1, 0)
    # 把第一条换成没登记的 C，就是不兼容的新身份，必须拒绝。
    incompatible = [replace(pair[0], speaker_id="C"), pair[1]]
    assert assign_pair(engine, incompatible, pair, {}, 0, len(a), 0) is None
