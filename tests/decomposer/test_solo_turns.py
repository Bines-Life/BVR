from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.solo_turns import (
    ORIGIN,
    group_turns,
    separate_solo_turns,
    speech_turns,
)
from bvr.vad import SpeechSegment

RATE = 16000


def test_similar_voices_each_return_to_their_own_group():
    # 两人共享明显的音色分量，每人各说两次，最后一小段属于第二人。
    a, b = np.array([0.72, 0.69, 0.0]), np.array([0.72, 0.0, 0.69])
    short = np.array([0.3, 0.0, 0.6])
    rows = np.repeat(np.stack([a, b, a, b, short])[:, None, :], 2, axis=1)
    np.testing.assert_array_equal(
        group_turns(rows, np.array([2, 2, 2, 2, 0.5])), [0, 1, 0, 1, 1]
    )
    # 一个模型不能独自决定并轨。
    rows[:, 0] = a
    rows[:, 1] = np.eye(3)[[0, 1, 0, 1, 1]]
    np.testing.assert_array_equal(group_turns(rows, np.ones(5) * 2), [0, 1, 0, 1, 1])
    rows[0, 0] = np.nan
    assert group_turns(rows, np.ones(5)) is None


def test_energy_pause_can_split_one_vad_segment_but_ignores_brief_dips():
    x = np.full(3 * RATE, 0.1, np.float32)
    x[1500:1750] = 0
    x[RATE : RATE + RATE // 10] = 0
    assert speech_turns(x, [SpeechSegment(0, len(x))], RATE) == [
        (0, RATE),
        (RATE + RATE // 10, len(x)),
    ]
    assert not speech_turns(x * 0, [SpeechSegment(0, len(x))], RATE)


def _engine():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False, single="speech")
    engine.models = SimpleNamespace()
    engine._gallery = None
    engine._gallery_warning = ""
    engine._semantic = None
    engine._segmenter = SimpleNamespace(
        segments=lambda x, _: [SpeechSegment(0, len(x))]
    )
    engine._diarizer = SimpleNamespace(
        local_activity=lambda layers, _: (
            np.ones((len(layers), 10, 1)),
            np.arange(10),
            0.02,
        )
    )

    def embed(x, _):
        return np.eye(2)[int(np.std(np.diff(x)) > 0.04)]

    engine._review_embedders = [SimpleNamespace(embed=embed)] * 2
    engine._embed_track = lambda x, _: embed(x, RATE)
    return engine


def _dialogue():
    t = np.arange(RATE * 2) / RATE
    a, b = [np.sin(2 * np.pi * t * hz) * 0.1 for hz in (180, 2100)]
    return np.concatenate(
        [p for y in (a, b, a, b) for p in (y, np.zeros(2000))]
    ).astype("float32")


def test_exclusive_clips_and_background_sum_without_blind_separation():
    engine, x = _engine(), _dialogue()
    result = separate_solo_turns(engine, x)
    assert result is not None
    (a, b), bg = result
    assert [len(a.clips), len(b.clips)] == [2, 2]
    assert a.origins == b.origins == (ORIGIN,)
    assert not np.any(a.audio * b.audio)
    assert np.all(a.audio[RATE * 2 : RATE * 4] == 0)
    assert np.all(b.audio[: RATE * 2] == 0)
    np.testing.assert_allclose(a.audio + b.audio + bg, x, atol=2e-7)
    engine.config = replace(engine.config, max_speakers=1)
    assert separate_solo_turns(engine, x) is None


@pytest.mark.parametrize(
    "fixed",
    [
        {"num_speakers": 2},
        # 基础配置采用 speech 模式，切换至 vocal 时要同时恢复音乐分离。
        {"single": "vocal", "enable_music_separation": True},
        {"identity_review": "off"},
        {"continuous_sepformer_stems": True},
        {"enable_diarization": False},
    ],
)
def test_explicit_constraints_keep_existing_route(fixed):
    engine = _engine()
    engine.config = replace(engine.config, **fixed)
    assert separate_solo_turns(engine, _dialogue()) is None


def test_second_offset_overlap_or_missing_evidence_vetoes_turn_slicing():
    engine = _engine()
    engine._diarizer.local_activity = lambda _, offset: (
        np.ones((1, 10, 2 if offset else 1)),
        np.arange(10),
        0.02,
    )
    assert separate_solo_turns(engine, _dialogue()) is None
    engine._diarizer.local_activity = lambda *_: None
    assert separate_solo_turns(engine, _dialogue()) is None


def test_single_utterance_needs_positive_activity_and_agreement_across_halves():
    engine, x = _engine(), _dialogue()
    a, b = x[: 2 * RATE], x[2 * RATE + 2000 : 4 * RATE + 2000]
    assert separate_solo_turns(engine, np.concatenate((a, b))) is None
    a = np.pad(a, 2000)
    result = separate_solo_turns(engine, a)
    assert result is not None and len(result[0]) == 1
    engine._diarizer.local_activity = lambda *_: (
        np.zeros((1, 10, 1)),
        np.arange(10),
        0.02,
    )
    assert separate_solo_turns(engine, a) is None
    assert separate_solo_turns(engine, x) is None


def test_denoising_does_not_erase_identity_evidence_from_the_input():
    engine, x = _engine(), _dialogue()
    # 增强器将两人的音色拉得完全一致。相同边界的原音仍然可区分两人。
    cleaned = np.tile(x[: 2 * RATE + 2000], 4)
    result = separate_solo_turns(engine, cleaned, original=x)
    assert result is not None
    (a, b), bg = result
    assert len(a.clips) == len(b.clips) == 2
    np.testing.assert_allclose(a.audio + b.audio + bg, cleaned, atol=2e-7)


def test_denoising_cannot_hide_repeated_overlap_in_the_raw_recording():
    engine, x = _engine(), _dialogue()

    def activity(signals, offset):
        assert len(signals) == 2
        labels = np.ones((2, 10, 2))
        labels[0, :, 1] = 0
        return labels, np.arange(10), 0.02

    engine._diarizer.local_activity = activity
    assert separate_solo_turns(engine, x, original=x * 1.1) is None
