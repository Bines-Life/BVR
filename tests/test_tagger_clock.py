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
        (192000, 16309),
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
