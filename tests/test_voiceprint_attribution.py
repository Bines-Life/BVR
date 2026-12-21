import threading
from dataclasses import replace

import numpy as np
import pytest

from bvr import EngineConfig, RecognitionStatus, VerificationStatus, VoiceprintEngine
from bvr.errors import EnrollmentError
from bvr.gallery import Gallery
from bvr.types import SemanticAssessment
from bvr.vad import SpeechSegment


def tone(first, second, seconds=1):
    t = np.arange(round(seconds * 16000)) / 16000
    return (
        0.1
        * (first * np.cos(2 * np.pi * 220 * t) + second * np.cos(2 * np.pi * 440 * t))
    ).astype("float32")


class ToneEmbedder:
    model_id = "two-tone"

    def embed(self, samples, sample_rate):
        spectrum = np.abs(np.fft.rfft(samples))
        bands = spectrum[[round(f * len(samples) / sample_rate) for f in (220, 440)]]
        return (bands / np.linalg.norm(bands)).astype("float32")


class ToneSegmenter:
    def segments(self, samples, sample_rate):
        block = sample_rate // 10
        active = [
            np.max(np.abs(samples[i : i + block])) > 0.01
            for i in range(0, len(samples), block)
        ]
        edges = np.flatnonzero(np.diff([False, *active, False])) * block
        return [
            SpeechSegment(start, min(end, len(samples)))
            for start, end in edges.reshape(-1, 2)
        ]


@pytest.fixture
def engine(tmp_path):
    eng = object.__new__(VoiceprintEngine)
    eng.config = EngineConfig()
    eng._segmenter = ToneSegmenter()
    eng._embedder = ToneEmbedder()
    eng._semantic = eng._denoiser = None
    eng._gallery_lock = threading.RLock()
    eng._gallery = Gallery(
        tmp_path / "voices.sqlite",
        model_id="two-tone",
        model_sha256="test",
        embedding_dim=2,
    )
    eng.enroll("alice", (tone(1, 0, 4), 16000))
    eng.enroll("bob", (tone(0, 1, 4), 16000))
    return eng


def two_turns(first, second):
    return (np.concatenate([first, np.zeros(16000, dtype="float32"), second]), 16000)


def test_clean_impostor_retains_raw_scores_and_respects_calibration(engine):
    engine.gallery.upsert_profile("bob", np.array([-1, 0]), replace=True)
    angle = np.deg2rad(-15)
    engine.gallery.upsert_profile("third", np.array([np.cos(angle), np.sin(angle)]))
    angle = np.deg2rad(55)
    speech = tone(np.cos(angle), np.sin(angle), 4)
    query = (np.pad(speech, 8000), 16000)
    result = engine.identify(query, top_k=1)
    assert result.status is RecognitionStatus.AMBIGUOUS
    assert result.reason == "insufficient_gallery_contrast"
    assert result.score == pytest.approx(np.cos(angle))
    assert result.candidates[0].speaker_id == "alice" and result.speaker_id is None
    assert [r.speaker_id for r in result.region_matches] == [None]
    assert engine.identify(query, threshold=0.525).speaker_id == "alice"
    assert engine.verify("alice", query).verified
    # A recording with speech throughout has no independent background estimate.
    assert engine.identify((speech, 16000)).speaker_id == "alice"
    engine.gallery.set_threshold("alice", 0.525)
    assert engine.identify(query).speaker_id == "alice"


def test_close_region_winners_do_not_invent_multiple_speakers(engine):
    query = two_turns(tone(1, 0.99), tone(0.99, 1))
    result = engine.identify(query, top_k=1)
    assert result.status is RecognitionStatus.AMBIGUOUS
    assert [r.speaker_id for r in result.region_matches] == [None, None]
    assert len(result.candidates) == 1
    assert result.candidates[0].margin < engine.config.match_margin


def test_full_recording_requires_one_supporting_registration(engine):
    class Speech:
        def assess(self, samples, sample_rate):
            return SemanticAssessment(speech_probability=1.0)

    engine._semantic = Speech()
    engine.enroll(
        "alice", [(tone(1, 0, 4), 16000), (tone(1, 0.04, 4), 16000)], replace=True
    )
    engine.gallery.upsert_profile("bob", np.array([0.5, -0.866]), replace=True)
    engine.gallery.upsert_profile("third", np.array([0.42, -0.91]))
    signal = tone(0.65, np.sqrt(1 - 0.65**2), 4)
    assert engine.identify((signal, 16000)).speaker_id == "alice"
    envelope = np.where(np.arange(len(signal)) % 1600 < 640, 0.05, 1.0)
    query = ((signal * envelope).astype(np.float32), 16000)
    result = engine.identify(query)
    assert result.status is RecognitionStatus.UNKNOWN
    assert result.reason == "insufficient_enrollment_support"
    assert result.candidates[0].speaker_id == "alice"
    assert result.score > result.threshold
    assert engine.identify((tone(1, 0.04, 4), 16000)).speaker_id == "alice"
    assert engine.identify(query, threshold=result.threshold).speaker_id == "alice"
    engine.gallery.set_threshold("alice", result.threshold)
    assert engine.identify(query).speaker_id == "alice"

    same_recording = (tone(1, 0, 4), 16000)
    engine.enroll("alice", [same_recording, same_recording], replace=True)
    assert engine.identify(query).speaker_id == "alice"


def test_inconsistent_recording_retains_confident_region_evidence(engine):
    query = two_turns(tone(1, 0), tone(0, 1))
    result = engine.identify(query)
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert [r.speaker_id for r in result.region_matches] == ["alice", "bob"]
    assert result.speaker_id is None and result.score is None
    check = engine.verify("alice", query)
    assert check.status is VerificationStatus.LOW_QUALITY and not check.verified
    engine.gallery.delete_profile("bob")
    assert engine.identify(query).status is RecognitionStatus.AMBIGUOUS


def test_threshold_precedence_applies_to_whole_recording_and_regions(engine):
    query = two_turns(tone(1, 0.5), tone(0.5, 1))
    for person in ("alice", "bob"):
        engine.gallery.set_threshold(person, 0.95)
    assert engine.identify(query).status is RecognitionStatus.UNKNOWN
    result = engine.identify(query, threshold=0.85)
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert [r.speaker_id for r in result.region_matches] == ["alice", "bob"]
    for person in ("alice", "bob"):
        engine.gallery.set_threshold(person, 0.7)
    result = engine.identify(query, threshold=0.95)
    assert result.status is RecognitionStatus.UNKNOWN
    assert [r.speaker_id for r in result.region_matches] == [None, None]


def test_contiguous_voices_use_disjoint_window_evidence(engine):
    source = (np.concatenate([tone(1, 0, 4), tone(0, 1, 2)]), 16000)
    result = engine.identify(source)
    assert len(result.analysis.regions) == 1
    assert result.status is RecognitionStatus.MULTIPLE_SPEAKERS
    assert result.reason == "different_profiles_matched_within_region"
    assert result.speaker_id is None
    assert [
        (r.index, r.start_seconds, r.end_seconds, r.speaker_id)
        for r in result.region_matches
    ] == [
        (0, 0.0, 2.0, "alice"),
        (0, 4.0, 6.0, "bob"),
    ]
    verification = engine.verify("alice", source)
    assert not verification.verified and verification.reason == "multiple_speakers"
    # The first and last 2 s of this shorter sample share a second of audio.
    short = engine.identify((np.concatenate([tone(1, 0, 1.5), tone(0, 1, 1.5)]), 16000))
    assert short.status is not RecognitionStatus.MULTIPLE_SPEAKERS
    assert len(short.region_matches) == 1


def test_long_sample_cannot_hide_another_speaker_on_replace(engine):
    original = engine.gallery.get_profile("alice")["embedding"]
    with pytest.raises(EnrollmentError, match="一致性"):
        engine.enroll(
            "alice", [(tone(0, 1, 10), 16000), (tone(1, 0), 16000)], replace=True
        )
    np.testing.assert_array_equal(
        engine.gallery.get_profile("alice")["embedding"], original
    )


def test_gallery_cutoff_reaches_verify_identify_and_regional_decisions(engine):
    # A third enrollment profile close to Alice sets a high cohort cutoff.
    engine.gallery.upsert_profile("similar", np.array([0.96, -0.28]))
    query = (tone(0.9, np.sqrt(1 - 0.9**2), 4), 16000)
    assert engine.verify("alice", query).verified
    assert engine.identify(query).speaker_id == "alice"
    report = engine.gallery.calibrate_threshold(minimum=0.525, target_far=0, apply=True)
    check = engine.verify("alice", query)
    assert not check.verified and check.threshold == report["threshold"]
    identified = engine.identify(query)
    assert identified.status is RecognitionStatus.UNKNOWN
    assert all(row.speaker_id is None for row in identified.region_matches)
    assert engine.verify("alice", query, threshold=0.8).verified
    engine.gallery.set_threshold("alice", 0.8)
    assert engine.identify(query).speaker_id == "alice"


def test_cross_recording_threshold_is_independent_of_identification_cutoff(engine):
    sources = [(tone(1, 0, 4), 16000), (tone(0.4, 0.9165, 4), 16000)]
    engine.config = replace(engine.config, match_threshold=0.1)
    with pytest.raises(EnrollmentError, match="注册录音之间"):
        engine.enroll("new", sources)
    engine.config = replace(engine.config, min_enrollment_sample_similarity=0.35)
    assert engine.enroll("new", sources).sample_count == 2


@pytest.mark.parametrize("legacy, expected", [(False, "alice"), (True, "bob")])
def test_full_context_uses_selected_enhancement(engine, legacy, expected):
    class Denoiser:
        def denoise(self, samples, sample_rate):
            return tone(1, 0, len(samples) / sample_rate)[:-32]

    engine.config = replace(
        engine.config, denoise_mode="always", legacy_raw_context=legacy
    )
    engine._denoiser = Denoiser()
    result = engine.identify((tone(0, 1, 4), 16000))
    assert result.analysis.regions[0].denoised
    assert result.speaker_id == expected


@pytest.mark.parametrize("threshold", [float("nan"), -0.1, 1.1])
def test_invalid_query_threshold_is_rejected(engine, threshold):
    with pytest.raises(ValueError, match="threshold"):
        engine.identify((tone(1, 0), 16000), threshold=threshold)
    with pytest.raises(ValueError, match="threshold"):
        engine.verify("alice", (tone(1, 0), 16000), threshold=threshold)


@pytest.mark.parametrize("raw_speech, expected_raw_vote", [(0.2, False), (0.9, True)])
def test_raw_context_can_only_contribute_after_independent_gate(
    engine, raw_speech, expected_raw_vote
):
    from types import SimpleNamespace

    assessments = iter(
        [
            SemanticAssessment(speech_probability=raw_speech),
            SemanticAssessment(speech_probability=0.9),
        ]
    )
    engine.config = replace(engine.config, denoise_mode="always")
    engine._semantic = SimpleNamespace(assess=lambda *_: next(assessments))
    engine._denoiser = SimpleNamespace(denoise=lambda *_: tone(1, 1, 4))
    internal = engine._analyze_internal((tone(0, 1, 4), 16000))
    expected = np.array([1.0, 1.0]) / np.sqrt(2)
    if expected_raw_vote:
        expected += [0.0, 1.0]
        expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(internal.embedding, expected, atol=1e-5)
