from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer.turn_refinement import split_recurrent_voices
from bvr.decomposer.types import _SpeechCandidate


def _candidate(turns):
    rate = 16000
    audio = np.zeros(18 * rate, dtype=np.float32)
    for start, end, hz in turns:
        time = np.arange((end - start) * rate) / rate
        audio[start * rate : end * rate] = 0.15 * np.sin(2 * np.pi * hz * time)
    clips = [(0, 4), (5, 7), (8, 10), (12, 14), (15, 17)]
    return _SpeechCandidate(
        audio,
        tuple((s, e, 0.9) for s, e in clips),
        np.array([1, 0, 0], dtype=np.float32),
        0.9,
        ("diarization:0+voxlock",),
        cluster_id=0,
    )


def _tone_identity(audio, rate):
    spectrum = abs(np.fft.rfft(audio))
    peaks = [spectrum[round(hz * len(audio) / rate)] for hz in (200, 400, 800)]
    return np.asarray(peaks) / np.linalg.norm(peaks)


def test_recurrent_identities_split_within_a_clip_and_preserve_audio():
    turns = [
        (0, 2, 200),
        (2, 4, 400),
        (5, 7, 200),
        (8, 10, 400),
        (12, 14, 200),
        (15, 17, 400),
    ]
    candidate = _candidate(turns)
    config = DecompositionConfig()
    children = split_recurrent_voices(
        candidate, [np.array([0, 0, 1])], _tone_identity, EngineConfig(), config
    )
    assert len(children) == 2
    np.testing.assert_array_equal(
        children[0].audio + children[1].audio, candidate.audio
    )
    for start, end, hz in turns:
        # Check the actual source waveform, including a change inside the first clip.
        middle = slice(round((start + 0.25) * 16000), round((end - 0.25) * 16000))
        child = next(
            c for c in children if np.argmax(c.embedding) == (0 if hz == 200 else 1)
        )
        np.testing.assert_array_equal(child.audio[middle], candidate.audio[middle])


@pytest.mark.parametrize(
    ("frequencies", "rival"),
    [
        ([200, 200, 200, 200, 200], [0, 0, 1]),
        ([400, 200, 200, 200, 200], [0, 0, 1]),
        ([200, 400, 200, 400, 200], [0, 1, 0]),
    ],
    ids=["single", "one_turn", "already_on_another_track"],
)
def test_refinement_rejects_unsupported_extra_voice(frequencies, rival):
    clips = [(0, 4), (5, 7), (8, 10), (12, 14), (15, 17)]
    turns = [(s, e, hz) for (s, e), hz in zip(clips, frequencies, strict=True)]
    candidate = _candidate(turns)
    children = split_recurrent_voices(
        candidate,
        [np.array(rival)],
        _tone_identity,
        EngineConfig(),
        DecompositionConfig(),
    )
    assert children == [candidate]


@pytest.mark.parametrize(
    "config", [DecompositionConfig(num_speakers=2), DecompositionConfig(max_speakers=1)]
)
def test_refinement_respects_caller_count_limits(config):
    engine = object.__new__(Decomposer)
    engine.config = config
    candidate = _candidate([(0, 4, 200)])
    state = SimpleNamespace(candidates=[candidate])
    engine._refine_diarization_tracks(state)
    assert state.candidates == [candidate]
