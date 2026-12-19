"""Verify the edit on a timeline with local channel swaps and protected song audio."""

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
    return _SpeechCandidate(
        audio.copy(),
        ((0, len(audio) / rate, 0.9),),
        np.array(vector),
        0.9,
        ("test",),
        speaker_id=identity,
    )


def test_reversed_outputs_stay_on_the_same_track_and_song_samples_survive(monkeypatch):
    rate = 1000
    a, b, bed, song = (
        np.random.default_rng(15).normal(0, 0.05, (4, 24 * rate)).astype("float32")
    )
    song[: 16 * rate] = 0
    song[19 * rate :] = 0
    mix = a + b + bed + song
    # Only the first 16 s can be edited. The final five seconds are tested but
    # rejected; both their waveforms and the protected singing must survive.
    original = candidate(a + 0.5 * b, [1, 0], rate, "A")
    residual = mix - original.audio - song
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
        start = (local.ctypes.data - mix.ctypes.data) // mix.itemsize
        end = start + len(local)
        seen.append((start / rate, end / rate))
        if start >= 19 * rate:
            return None
        p = [
            candidate(a[start:end], [1, 0], rate, "A"),
            candidate(b[start:end], [0, 1], rate, "B"),
        ]
        return MusicPair(p if start == 0 else p[::-1], bed[start:end], False)

    monkeypatch.setattr("bvr.decomposer.music_overlap.verified_music_pair", separate)
    tracks, bg = recover_music_overlap(
        engine, MasterAudio(mix[:, None], rate), mix, 1.0, [original], residual
    )
    assert seen == [(0, 9), (7, 16), (19, 24)]
    assert [c.speaker_id for c in tracks] == ["A", "B"]
    assert engine._music_first_state.verified_overlap_intervals == ((0, 16),)
    for c, target in zip(tracks, (a, b), strict=True):
        sl = slice(0, round(15.98 * rate))
        np.testing.assert_allclose(c.audio[sl], target[sl], atol=1e-7)
    np.testing.assert_array_equal(
        tracks[0].audio[16 * rate :], original.audio[16 * rate :]
    )
    assert not np.any(tracks[1].audio[16 * rate :])
    np.testing.assert_array_equal(bg[16 * rate :], residual[16 * rate :])
    np.testing.assert_allclose(
        tracks[0].audio + tracks[1].audio + bg + song, mix, atol=1e-7
    )
    assert tracks[1].clips == ((0, 16, 0.9),)
    assert engine._music_first_state.overlap_residual_ratio > 0.1


def test_local_replacement_cannot_relabel_a_registered_speaker():
    rate = 1000
    a, b = np.random.default_rng(238).normal(size=(2, 2 * rate)).astype("float32")
    pair = [candidate(a, [1, 0], rate, "A"), candidate(b, [0, 1], rate, "B")]
    engine = SimpleNamespace(
        sample_rate=rate, config=DecompositionConfig(), _engine_config=EngineConfig()
    )
    assert assign_pair(engine, pair, pair[::-1], {}, 0, len(a), 0) == (1, 0)
    incompatible = [replace(pair[0], speaker_id="C"), pair[1]]
    assert assign_pair(engine, incompatible, pair, {}, 0, len(a), 0) is None
