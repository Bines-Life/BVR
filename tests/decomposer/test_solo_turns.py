from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import solo_turns
from bvr.decomposer.echo_filter import EchoPath
from bvr.decomposer.solo_turns import (
    ECHO_TURN_ORIGIN,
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


@pytest.fixture
def reflected(monkeypatch):
    engine = _engine()
    dry = _dialogue()
    path = EchoPath(((1024, 0.35),))
    # 留出独立的衰减区和深停顿，分开两条不同的声纹模板。
    wet = np.concatenate(
        [path.apply(np.pad(part, (0, 4000))) for part in np.split(dry, 4)]
    )

    def activity(signals, offset):
        slots = 2 if len(signals[0]) > 3 * RATE else 1
        return np.ones((1, 150, slots)), np.arange(150) * 160, 0.01

    engine._diarizer.local_activity = activity
    engine._blind_separator = SimpleNamespace(
        separate=lambda z: (z.copy(), np.zeros_like(z), np.zeros_like(z))
    )
    monkeypatch.setattr(solo_turns, "estimate_echo", lambda z, rate: path)
    return engine, wet


def test_verified_reflections_keep_wet_audio_and_repeated_turns(reflected):
    engine, wet = reflected
    result = separate_solo_turns(engine, wet)
    assert result is not None
    (a, b), residual = result
    assert a.origins == b.origins == (ORIGIN, ECHO_TURN_ORIGIN)
    assert [len(t.clips) for t in (a, b)] == [2, 2]
    assert not np.any(a.audio * b.audio)
    np.testing.assert_allclose(a.audio + b.audio + residual, wet, atol=1e-7)
    # 原信号停止后仍可听到本人的反射，去反射只用于检查身份。
    np.testing.assert_allclose(
        a.audio[2 * RATE : 2 * RATE + 900], wet[2 * RATE : 2 * RATE + 900], atol=1e-7
    )
    assert np.linalg.norm(a.audio[2 * RATE : 2 * RATE + 900]) > 0.1


@pytest.mark.parametrize(
    "reason",
    [
        "no path",
        "missing views",
        "overlap",
        "unexplained",
        "shifted overlap",
        "conflicting voices",
        "filtered",
        "no blind",
        "fixed count",
        "gallery",
        "low energy",
    ],
)
def test_reflection_evidence_is_required_for_every_turn(reflected, reason, monkeypatch):
    engine, wet = reflected
    if reason == "no path":
        monkeypatch.setattr(solo_turns, "estimate_echo", lambda z, rate: None)
    if reason == "missing views":
        engine._blind_separator = None
    if reason == "overlap":
        engine._diarizer.local_activity = lambda *args: (
            np.ones((1, 150, 2)),
            np.arange(150) * 160,
            0.01,
        )
    if reason == "unexplained":
        engine._blind_separator.separate = lambda z: (np.zeros_like(z),) * 3
    if reason == "shifted overlap":

        def views(engine, z):
            other = np.random.default_rng(19).normal(0, 0.03, len(z))
            quiet = np.zeros_like(z)
            alone = np.stack([z, quiet, quiet])
            return [alone, alone, np.stack([z - other, other, quiet])]

        monkeypatch.setattr(solo_turns, "separation_views", views)
    if reason == "conflicting voices":
        # 去反射后每一段都变成同一个声纹，与原录音不一致。
        def wrong(y):
            return (np.sin(np.arange(len(y)) * 0.1) * 0.1).astype("float32")

        monkeypatch.setattr(
            solo_turns, "estimate_echo", lambda *args: SimpleNamespace(invert=wrong)
        )
    if reason == "no blind":
        engine.config = replace(engine.config, enable_blind_speaker_separation=False)
    if reason == "fixed count":
        engine.config = replace(engine.config, num_speakers=2)
    if reason == "gallery":
        engine._gallery_warning = "unavailable"
    if reason == "low energy":
        wet = np.zeros_like(wet)
    original = wet.copy() if reason == "filtered" else None
    assert separate_solo_turns(engine, wet, original=original) is None


@pytest.mark.parametrize(
    "invalid", ["none", "nan", "empty", "no activity", "bad hop", "invalid rank"]
)
def test_invalid_mixture_reading_does_not_trigger_reflection_analysis(
    reflected, monkeypatch, invalid
):
    engine, wet = reflected
    original = engine._diarizer.local_activity

    def read(signals, offset):
        if len(signals[0]) < 3 * RATE:
            return original(signals, offset)
        if invalid == "none":
            return None
        labels = np.ones((1, 120, 2))
        if invalid == "nan":
            labels[0, 0, 0] = np.nan
        if invalid == "empty":
            labels = labels[:, :0]
        if invalid == "no activity":
            labels.fill(0)
        if invalid == "invalid rank":
            labels = labels[0]
        return labels, np.arange(120), (np.nan if invalid == "bad hop" else 0.01)

    engine._diarizer.local_activity = read
    monkeypatch.setattr(
        solo_turns,
        "estimate_echo",
        lambda *args: pytest.fail("invalid observations must not enable echo recovery"),
    )
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize(
    "invalid", [None, (), (None, None, None), np.array(0), np.ones((3, 10))]
)
def test_unavailable_separation_does_not_verify_single_speaker(reflected, invalid):
    engine, wet = reflected
    engine._blind_separator.separate = lambda z: invalid
    assert separate_solo_turns(engine, wet) is None


def test_short_quiet_concurrent_speaker_can_veto_a_whole_turn(reflected, monkeypatch):
    engine, _ = reflected
    strong, weak = np.random.default_rng(806).normal(0, 0.05, (2, 4 * RATE))
    weak[3000:] = 0
    weak *= 0.19
    assert np.linalg.norm(weak) < 0.08 * np.linalg.norm(strong)
    views = [
        np.roll(np.stack([strong, weak, np.zeros_like(weak)]), k, axis=0)
        for k in range(3)
    ]
    monkeypatch.setattr(solo_turns, "separation_views", lambda *args: views)
    # 整段平均与 320 ms 重叠门槛都会漏掉这个插话。三个视图的同帧证据一致。
    assert not solo_turns._no_concurrent_image(engine, strong + weak)
