"""模型输入、事件时间轴与无标签证据的边界。"""

from __future__ import annotations

import os
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, EngineConfig, VoiceprintEngine
from bvr.asr import SemanticCutPolicy, Transcriber
from bvr.decomposer.soundtrack_residual import unsupported_turn
from bvr.decomposer.types import _SpeechCandidate
from bvr.errors import EnrollmentError
from bvr.models import default_models_dir
from bvr.models.manifest import AUDIO_TAGGER_LABELS, AUDIO_TAGGER_MODEL
from bvr.semantic import SemanticAssessor
from bvr.soundscape import SoundscapeAnalyzer
from bvr.types import SemanticAssessment
from bvr.vad import SpeechSegment


@pytest.fixture
def tagger():
    assessor = object.__new__(SemanticAssessor)
    assessor._tagger = Mock()
    assessor._tagger.compute.return_value = [SimpleNamespace(name="Speech", prob=0.9)]
    assessor._label_count = 1
    assessor._lock = RLock()
    return assessor


@pytest.mark.parametrize(
    ("rate", "minimum"),
    [
        (1000, 85),
        (1001, 86),
        (8000, 680),
        (11025, 937),
        (16000, 1360),
        (16001, 1360),
        (22050, 1873),
        (44100, 3746),
        (48000, 4078),
        (192000, 16309),
    ],
)
def test_native_tagger_checks_duration_on_its_resampled_clock(tagger, rate, minimum):
    data = np.ones(minimum + 1, dtype=np.float32)
    data.setflags(write=False)
    for n in (0, 1, minimum - 1):
        assert tagger.probabilities(data[:n], rate) == {}
        assert tagger.assess(data[:n], rate) == SemanticAssessment()
        assert tagger.speech_probability(data[:n], rate) == 0
    tagger._tagger.create_stream.assert_not_called()
    assert tagger.probabilities(data[:minimum], np.int32(rate)) == {"Speech": 0.9}
    assert tagger.assess(data, rate).speech_probability == 0.9
    assert tagger._tagger.compute.call_count == 2
    with pytest.raises(ValueError, match="window_seconds"):
        SoundscapeAnalyzer(tagger, window_seconds=(minimum - 1) / rate).frames(
            data, rate
        )
    grid = SoundscapeAnalyzer(
        tagger, window_seconds=minimum / rate, hop_seconds=1 / rate
    )
    (one,) = grid.frames(data[:1], rate)
    assert (one.start, one.end) == (0, 1 / rate)
    sr, samples = (
        tagger._tagger.create_stream.return_value.accept_waveform.call_args.args
    )
    assert sr == rate and len(samples) == minimum
    assert samples[0] == 1 and not any(samples[1:])


@pytest.mark.parametrize("rate", [134219, 192001, 268438, 384001, 767999])
def test_tagger_handles_large_clock_without_losing_source_alignment(tagger, rate):
    minimum = 1359 * rate // 16000 + 1
    samples = np.zeros(minimum, dtype="f4")
    samples[round(rate / 20)] = 1
    samples.setflags(write=False)
    assert not tagger.probabilities(samples[:-1], rate)
    tagger._tagger.compute.assert_not_called()
    (frame,) = SoundscapeAnalyzer(tagger, window_seconds=minimum / rate).frames(
        samples, rate
    )
    assert (frame.start, frame.end) == (0, minimum / rate)
    feed = tagger._tagger.create_stream.return_value.accept_waveform
    target, data = feed.call_args.args
    assert target == 16000 and len(data) == 1360
    assert np.argmax(data) == 800
    # 跨内部块边界后，尾部脉冲仍落在正确的全局采样点。
    long = np.zeros(262145, dtype="f4")
    long[-235552] = 1
    assert tagger.probabilities(long[::-1], rate)
    target, data = feed.call_args.args
    assert target == 16000 and len(data) == (len(long) * 16000 + rate - 1) // rate
    assert np.argmax(data) == round(235551 * 16000 / rate)


@pytest.mark.parametrize(
    "value", [1e-320, np.nan, np.inf, -1, True, np.bool_(False), 10**400]
)
def test_bad_event_time_rejected_before_tagger_call(tagger, value):
    for name in ("window_seconds", "hop_seconds"):
        with pytest.raises(ValueError):
            DecompositionConfig(**{"event_" + name: value})
        with pytest.raises(ValueError):
            analyzer = SoundscapeAnalyzer(tagger, **{name: value})
            analyzer.frames(np.zeros(1600, dtype="f4"))
    tagger._tagger.create_stream.assert_not_called()


def test_native_window_bounds_only_apply_when_enabled(tagger, monkeypatch):
    for window in (1359 / 16000, 60 + 1 / 16000, 1e30):
        for events, music in ((True, True), (False, True), (True, False)):
            with pytest.raises(ValueError, match="event_window_seconds"):
                DecompositionConfig(
                    event_window_seconds=window,
                    enable_event_tracks=events,
                    enable_music_separation=music,
                )
        assert DecompositionConfig(single="speech", event_window_seconds=window)
        assert DecompositionConfig(
            enable_event_tracks=False,
            enable_music_separation=False,
            event_window_seconds=window,
        )
    assert DecompositionConfig(event_window_seconds=0.085, event_hop_seconds=1 / 16000)
    assert DecompositionConfig(event_window_seconds=60, event_hop_seconds=90)
    monkeypatch.setattr(
        np,
        "pad",
        Mock(side_effect=AssertionError("must not allocate an oversized pad")),
    )
    for assessor in (tagger, Mock()):
        with pytest.raises(ValueError, match="window_seconds"):
            SoundscapeAnalyzer(assessor, window_seconds=1e200).frames(np.ones(1))
    with pytest.raises(ValueError, match="window_seconds"):
        SoundscapeAnalyzer(tagger, window_seconds=60.01).frames(np.ones(1))
    with pytest.raises(ValueError, match="60"):
        Transcriber(
            auto_download=False,
            stream_semantic_policy=SemanticCutPolicy(window_seconds=61),
        )
    tagger._tagger.create_stream.assert_not_called()


def test_long_recording_is_not_limited_to_one_tagger_window(tagger):
    # 用户把整段录音交给分窗分析器，只有窗口长度受限。
    data = np.ones(65009, dtype="f4")
    frames = SoundscapeAnalyzer(tagger, window_seconds=60, hop_seconds=60).frames(
        data, 1000
    )
    assert [(f.start, f.end) for f in frames] == [(0, 60), (60, 65.009)]
    assert tagger._tagger.compute.call_count == 2


def test_no_false_final_frame_and_no_guess_for_an_empty_response():
    assessor = Mock()
    assessor.probabilities.return_value = {}
    progress = []
    # 0.07 / 0.01 在二进制浮点中略大于 7，不能多报第八帧。
    analyzer = SoundscapeAnalyzer(
        assessor,
        window_seconds=0.04,
        hop_seconds=0.01,
        confidence_threshold=0,
        progress=lambda done, total: progress.append((done, total)),
    )
    data = np.arange(1120, dtype=np.float32)
    assert analyzer.frames(data[:0]) == []
    frames = analyzer.frames(data)
    assert [(f.start, f.end) for f in frames] == [
        (i / 100, (i + 1) / 100) for i in range(7)
    ]
    assert all(f.family == "unknown" and not f.events for f in frames)
    assert progress == [(i, 7) for i in range(1, 8)]
    assert all(
        len(call.args[0]) == 640 for call in assessor.probabilities.call_args_list
    )


def test_low_rate_custom_analyzer_keeps_subsecond_steps():
    assessor = Mock()
    assessor.probabilities.return_value = {"Music": 0.9}
    sr = 49
    x = np.arange(7, dtype=np.float32)
    grid = SoundscapeAnalyzer(assessor, window_seconds=1 / sr, hop_seconds=3 / sr)
    frames = grid.frames(x, sr)
    assert [(f.start, f.end) for f in frames] == [
        (0, 3 / sr),
        (3 / sr, 6 / sr),
        (6 / sr, 7 / sr),
    ]
    assert [c.args[0].tolist() for c in assessor.probabilities.call_args_list] == [
        [1.0],
        [4.0],
        [6.0],
    ]


def test_missing_semantic_evidence_never_confirms_or_discards_speech(tagger):
    raw = np.full(1024, 0.15, np.float32)
    cfg = EngineConfig(min_raw_speech_evidence=0, speech_probability_threshold=0)
    e = object.__new__(VoiceprintEngine)
    e.config = cfg
    e._semantic = tagger
    e._denoiser = Mock()
    assert e._select_variant(raw, tagger.assess(raw)) is None
    e._denoiser.denoise.assert_not_called()
    d = object.__new__(Decomposer)
    d.config = DecompositionConfig(
        semantic_speech_threshold=0, min_speaker_track_seconds=0.01
    )
    d._engine_config = cfg
    d._semantic = tagger
    d._segmenter = Mock()
    d._segmenter.segments.return_value = [SpeechSegment(0, len(raw))]
    assert d._analyze_separated_stem(raw, "test") is None
    assert d._analyze_candidate(raw, "test") is None
    assert not d._has_unresolved_speech(raw)
    d.config = DecompositionConfig()
    d._segmenter.segments.return_value = []
    tagger._tagger.compute.return_value = [SimpleNamespace(name="Music", prob=0.9)]
    candidate = _SpeechCandidate(
        raw, ((0.0, len(raw) / 16000, 0.9),), np.ones(2), 0.9, ()
    )
    assert not unsupported_turn(d, candidate)
    tagger._tagger.create_stream.assert_not_called()


def test_full_window_no_labels_and_explicit_zero_are_distinct(tagger):
    raw = np.full(16000, 0.15, np.float32)
    d = object.__new__(Decomposer)
    d.config = DecompositionConfig(semantic_speech_threshold=0)
    d._engine_config = EngineConfig()
    d._semantic = tagger
    d._segmenter = Mock()
    d._segmenter.segments.return_value = [SpeechSegment(0, len(raw))]
    d._embed_track = Mock(return_value=np.ones(2))
    tagger._label_count = 527
    tagger._tagger.compute.return_value = []
    assert tagger.speech_probability(raw) == 0.0
    tagger._tagger.compute.reset_mock()
    assert d._analyze_candidate(raw, "test") is None
    tagger._tagger.compute.assert_called_once()
    d._embed_track.assert_not_called()
    tagger._tagger.compute.return_value = [SimpleNamespace(name="Speech", prob=0.0)]
    candidate = d._analyze_candidate(raw, "test")
    assert candidate is not None and candidate.clips == ((0, 1, 0.0),)
    assert tagger._tagger.compute.call_count == 2
    d._embed_track.assert_called_once()
    d._semantic = Mock()
    d._semantic.assess.return_value = SemanticAssessment()
    assert d._analyze_candidate(raw, "test") is None
    d._semantic.assess.assert_called_once()


@pytest.mark.integration
def test_real_tagger_minimum_and_short_voiceprint_region(tmp_path):
    if os.getenv("BVR_RUN_INTEGRATION") != "1" or not os.getenv("BVR_ASR_TEST_WAV"):
        pytest.skip("requires offline models and the pinned speech fixture")
    root = default_models_dir()
    config = EngineConfig(
        auto_download=False,
        num_threads=1,
        enable_denoiser=False,
        min_speech_ms=1,
        min_audio_seconds=0.001,
        vad_threshold=0.03,
        min_raw_speech_evidence=0,
        speech_probability_threshold=0,
    )
    assessor = SemanticAssessor(
        root / AUDIO_TAGGER_MODEL.filename, root / AUDIO_TAGGER_LABELS.filename, config
    )
    for rate, minimum in (
        (1000, 85),
        (1001, 86),
        (8000, 680),
        (11025, 937),
        (16000, 1360),
        (16001, 1360),
        (44100, 3746),
        (48000, 4078),
        (134217, 11401),
        (134219, 11401),
        (192000, 16309),
        (192001, 16309),
        (192002, 16309),
        (384001, 32617),
        (767999, 65232),
    ):
        x = np.full(minimum + 1, 0.001, dtype=np.float32)
        assert not assessor.probabilities(x[:-2], rate)
        assert len(assessor.probabilities(x[:-1], rate)) == 527
        assert len(assessor.probabilities(x, rate)) == 527
    pcm, rate = sf.read(os.environ["BVR_ASR_TEST_WAV"], dtype="float32")
    assert rate == 16000
    engine = VoiceprintEngine(config, gallery_path=tmp_path / "test.sqlite3")
    for n in (1024, 1359):
        source = (pcm[rate : rate + n], rate)
        result = engine.analyze(source)
        assert result.regions and not any(region.accepted for region in result.regions)
        assert result.speech_seconds == 0 and not result.quality.accepted
        with pytest.raises(EnrollmentError):
            engine.enroll("short", source)
    assert not engine.gallery.list_profiles()
