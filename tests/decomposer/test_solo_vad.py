"""明确指定单条语音时的 VAD 路由、片段边界及退化保护。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.vad import SpeechSegment

SOLO = DecompositionConfig(
    auto_download=False,
    single="speech",
    num_speakers=1,
    enable_diarization=False,
    enable_target_extraction=False,
    enable_blind_speaker_separation=False,
)
ORIGIN = "silero:single_speaker"
RATE = 16000


def _engine(config=SOLO):
    obj = object.__new__(Decomposer)
    obj.config = config
    obj._engine_config = EngineConfig(auto_download=False)
    obj._semantic = None
    obj._segmenter = Mock()
    obj._embed_track = Mock(return_value=np.array([0.6, 0.8]))
    obj._conventional_progress = Mock()
    obj._initialize_conventional_state = lambda x: SimpleNamespace(
        candidates=[], residual=x.copy(), warnings=[]
    )
    obj._finalize_conventional_candidates = Mock(
        side_effect=lambda s: (s.candidates, s.residual, s.warnings)
    )
    obj._run_sepformer_frontends = Mock()
    obj._run_blind_peeling = Mock()
    obj._extract_diarization_candidates = Mock()
    return obj


@pytest.mark.parametrize(
    "other",
    [
        {"num_speakers": -1},
        {"num_speakers": -1, "max_speakers": 1},
        {"num_speakers": 2},
        {"single": "all"},
        {"single": "vocal"},
        {"single": "remix"},
        {"enable_diarization": True},
        {"enable_target_extraction": True},
        {"enable_blind_speaker_separation": True},
        {"gallery_guided": True},
        {"continuous_sepformer_stems": True},
        {"refine_crowded_speech": True},
        {"cinematic_vocals": True},
        {"recover_dialogue_gaps": True},
    ],
)
def test_does_not_infer_single_speaker_from_missing_models_or_count_limit(other):
    obj = _engine(
        replace(SOLO, enable_music_separation=True, enable_event_tracks=True, **other)
    )
    obj._diarizer = obj._extractor = obj._blind_separator = None
    obj._extract_conventional_speech_tracks(np.zeros(RATE, dtype="float32"))
    obj._segmenter.segments.assert_not_called()
    obj._run_sepformer_frontends.assert_called_once()
    obj._run_blind_peeling.assert_called_once()
    obj._extract_diarization_candidates.assert_called_once()
    obj._finalize_conventional_candidates.assert_called_once()


@pytest.mark.parametrize("limit", [1, 8])
def test_voice_uses_vad_only_with_explicit_single_speaker_and_all_frontends_off(limit):
    obj = _engine(replace(SOLO, max_speakers=limit))
    obj._segmenter.segments.return_value = [
        SpeechSegment(0, 11200),
        SpeechSegment(16000, 24000),
        SpeechSegment(48000, 64000),
    ]
    mix = np.random.default_rng(754).normal(0, 0.06, 4 * RATE).astype("float32")
    original = mix.copy()
    (voice,), residual, _ = obj._extract_conventional_speech_tracks(mix)
    assert voice.origins == (ORIGIN,)
    assert voice.speaker_id is None
    assert obj._embed_track.call_args.args[1] == [(0, 0.7), (1, 1.5), (3, 4)]
    assert voice.clips[0][0] == 0
    assert voice.clips[-1][1] == 4
    assert np.all(voice.audio[2 * RATE : 2 * RATE + 3200] == 0)
    np.testing.assert_array_equal(mix, original)
    np.testing.assert_allclose(voice.audio + residual, mix, atol=1e-7)
    obj._run_sepformer_frontends.assert_not_called()
    obj._run_blind_peeling.assert_not_called()
    obj._extract_diarization_candidates.assert_not_called()
    obj._finalize_conventional_candidates.assert_called_once()


@pytest.mark.parametrize("span, amplitude", [(0, 0.2), (8000, 0.2), (16000, 0.0001)])
def test_padding_cannot_establish_a_candidate(span, amplitude):
    obj = _engine()
    obj._segmenter.segments.return_value = (
        [SpeechSegment(RATE, RATE + span)] if span else []
    )
    mix = np.full(3 * RATE, amplitude, dtype="float32")
    assert obj._analyze_candidate(mix, ORIGIN) is None
    obj._embed_track.assert_not_called()


@pytest.mark.parametrize("origin,pad", [(ORIGIN, 0), ("other", 0.25)])
def test_disabled_padding_and_other_routes_preserve_unpadded_voice(origin, pad):
    obj = _engine(replace(SOLO, diarization_boundary_padding_seconds=pad))
    obj._segmenter.segments.return_value = [SpeechSegment(RATE, 2 * RATE)]
    mix = np.random.default_rng(1218).normal(0, 0.05, 3 * RATE).astype("float32")
    voice = obj._analyze_candidate(mix, origin)
    assert voice.clips == ((1, 2, 1),)
    assert not voice.audio[:RATE].any()
    assert not voice.audio[2 * RATE :].any()


@pytest.mark.parametrize(
    "pad,expected",
    [
        (0.0, [(0.5, 1.25), (1.6, 2.4)]),
        (0.1, [(0.4, 1.35), (1.5, 2.5)]),
        (0.25, [(0.3, 2.6)]),
        (1.0, [(0.3, 2.6)]),
    ],
)
def test_only_confirmed_regions_receive_bounded_non_overlapping_context(pad, expected):
    obj = _engine(replace(SOLO, diarization_boundary_padding_seconds=pad, fade_ms=0.0))
    obj._segmenter.segments.return_value = [
        SpeechSegment(8000, 20000),
        SpeechSegment(25600, 38400),
    ]
    mix = np.random.default_rng(4352).normal(0, 0.05, 3 * RATE).astype("float32")
    (voice,), residual, _ = obj._extract_conventional_speech_tracks(mix)
    np.testing.assert_allclose([(a, b) for a, b, _ in voice.clips], expected)
    assert obj._embed_track.call_args.args[1] == [(0.5, 1.25), (1.6, 2.4)]
    mask = np.zeros(len(mix), dtype=bool)
    for a, b in expected:
        mask[round(a * RATE) : round(b * RATE)] = True
    np.testing.assert_array_equal(voice.audio, np.where(mask, mix, 0))
    np.testing.assert_array_equal(residual, np.where(mask, 0, mix))


def _motor():
    time = np.arange(2 * RATE) / RATE
    noise = np.random.default_rng(104).normal(0, 0.001, len(time))
    return (0.11 * np.sin(2 * np.pi * 110 * time) + noise).astype("float32")


def test_sustained_narrowband_noise_does_not_claim_voice_or_subtract_samples():
    obj = _engine()
    mix = _motor()
    obj._segmenter.segments.return_value = [SpeechSegment(0, len(mix))]
    candidates, residual, _ = obj._extract_conventional_speech_tracks(mix)
    assert not candidates
    np.testing.assert_array_equal(residual, mix)


@pytest.mark.parametrize("kind", ["short", "varying", "tail", "middle"])
def test_protect_short_clips_pitch_changes_and_last_window(kind):
    obj = _engine()
    mix = _motor()
    if kind == "short":
        mix = mix[:12000]
    elif kind == "varying":
        # 110 Hz 的整数倍仍会被识别为同一个周期。
        mix[4000:8000] = 0.1 * np.sin(2 * np.pi * 169 * np.arange(4000) / RATE)
        mix[8000:12000] = 0.1 * np.sin(2 * np.pi * 237 * np.arange(4000) / RATE)
    elif kind == "middle":
        mix[18000:24000] += 0.03 * np.sin(2 * np.pi * 750 * np.arange(6000) / RATE)
    else:
        mix[-2400:] += np.random.default_rng(423).normal(0, 0.05, 2400)
    obj._segmenter.segments.return_value = [SpeechSegment(0, len(mix))]
    (voice,), residual, _ = obj._extract_conventional_speech_tracks(mix)
    np.testing.assert_allclose(voice.audio + residual, mix, atol=1e-7)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "length,level,kept",
    [(12000, 0.06, True), (7200, 0.06, False), (12000, 0.0002, False)],
)
def test_discard_each_noise_interval_before_duration_level_and_embedding(
    first, length, level, kept
):
    obj = _engine()
    noise = _motor()
    gap = np.zeros(2208, dtype="float32")
    speech = np.random.default_rng(759).normal(0, level, length).astype("float32")
    if first:
        mix = np.concatenate((noise, gap, speech))
        start, end = len(noise) + len(gap), len(noise) + len(gap) + length
        noise_start, noise_end = 0, len(noise)
    else:
        mix = np.concatenate((speech, gap, noise))
        start, end = 0, length
        noise_start, noise_end = length + len(gap), len(mix)
    obj._segmenter.segments.return_value = sorted(
        [SpeechSegment(start, end), SpeechSegment(noise_start, noise_end)],
        key=lambda s: s.start_sample,
    )
    voices, residual, _ = obj._extract_conventional_speech_tracks(mix)
    np.testing.assert_array_equal(residual[noise_start:noise_end], noise)
    if not kept:
        assert not voices
        obj._embed_track.assert_not_called()
        return
    (voice,) = voices
    assert obj._embed_track.call_args.args[1] == [(start / RATE, end / RATE)]
    assert not obj._embed_track.call_args.args[0][noise_start:noise_end].any()
    assert len(voice.clips) == 1
    a, b, _ = voice.clips[0]
    assert round(a * RATE) >= noise_end if first else round(b * RATE) <= noise_start
    np.testing.assert_allclose(voice.audio + residual, mix, atol=1e-7)


def test_padding_does_not_bridge_gaps_after_context_extension():
    obj = _engine()
    obj._segmenter.segments.return_value = [
        SpeechSegment(0, RATE),
        SpeechSegment(23200, 40000),
    ]
    mix = np.random.default_rng(561).normal(0, 0.06, 3 * RATE).astype("float32")
    (voice,), residual, _ = obj._extract_conventional_speech_tracks(mix)
    np.testing.assert_allclose(
        [(a, b) for a, b, _ in voice.clips], [(0.0, 1.2), (1.25, 2.7)]
    )
    np.testing.assert_array_equal(residual[19200:20000], mix[19200:20000])
