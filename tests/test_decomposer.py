from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.audio import MasterAudio
from bvr.config import EngineConfig
from bvr.decomposer import (
    Decomposer,
    DecompositionConfig,
    _fade_regions,
    _normalized_with_gain,
    _resample_to_master,
    _SpeechCandidate,
)
from bvr.errors import BvrError
from bvr.separation import DiarizationResult, DiarizationSegment


class _FrequencyEmbedder:
    """Map a 220 Hz tone to speaker A and a 440 Hz tone to speaker B."""

    def __init__(self) -> None:
        self.sample_rate = 16000

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float64)
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        peak = float(frequencies[int(np.argmax(spectrum))])
        if peak < 330.0:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


def _tone(frequency: float, amplitude: float, seconds: float) -> np.ndarray:
    time = np.arange(round(seconds * 16000), dtype=np.float64) / 16000.0
    return (amplitude * np.cos(2 * np.pi * frequency * time)).astype(np.float32)


def test_normalization_gain_restores_original_scale() -> None:
    original = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.02
    scaled, gain = _normalized_with_gain(original)
    assert gain > 1.0
    assert float(np.sqrt(np.mean(scaled**2))) > float(np.sqrt(np.mean(original**2)))
    np.testing.assert_allclose(scaled / gain, original - original.mean(), atol=1e-5)


def test_region_mask_zeros_outside_and_applies_fade() -> None:
    samples = np.ones(16000, dtype=np.float32)
    result = _fade_regions(samples, 16000, [(0.25, 0.75)], fade_ms=10)
    assert np.all(result[:4000] == 0)
    assert np.all(result[12000:] == 0)
    assert result[8000] == 1.0
    assert result[4000] == 0.0
    assert 0.0 < result[4001] < result[4080] < 1.0


def test_resample_to_master_aligns_exact_length() -> None:
    master = MasterAudio(
        samples=np.zeros((44100 * 2, 2), dtype=np.float32),
        sample_rate=44100,
    )
    aligned = _resample_to_master(np.ones(16000, dtype=np.float32), 16000, master)
    assert aligned.shape == (88200,)
    assert aligned.dtype == np.float32


def test_duplicate_detection_prefers_aligned_waveform_over_blended_embedding() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    first = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32),
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    same_wave = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32) * 0.5,
            "embedding": np.array([0.0, 1.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    different = type(
        "CandidateLike",
        (),
        {
            "audio": np.concatenate(
                [np.ones(8000, dtype=np.float32), -np.ones(8000, dtype=np.float32)]
            ),
            "embedding": np.array([0.85, 0.52], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    assert engine._duplicate_index(same_wave, [first]) == 0
    assert engine._duplicate_index(different, [first]) is None


def test_duplicate_detection_does_not_waveform_merge_distinct_anonymous_clusters() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    first = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
        cluster_id=0,
    )
    different_cluster = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([0.85, 0.5268], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:1+voxlock",),
        cluster_id=1,
    )

    assert engine._duplicate_index(different_cluster, [first]) is None


def test_final_candidate_selection_uses_count_hint_but_keeps_strong_blind_pair() -> None:
    def candidate(duration: float) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.zeros(1, dtype=np.float32),
            clips=((0.0, duration, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=("voxlock:blind_peel",),
        )

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)

    pruned = engine._select_final_candidates(
        [candidate(0.79), candidate(5.2), candidate(0.96)], 2
    )
    strong_pair = engine._select_final_candidates(
        [candidate(6.8), candidate(5.3)], 1
    )
    weak_fragment = engine._select_final_candidates(
        [candidate(9.8), candidate(2.3)], 1
    )
    engine.config = DecompositionConfig(num_speakers=1, max_speakers=4)
    explicit_one = engine._select_final_candidates(
        [candidate(6.8), candidate(5.3)], 1
    )
    engine.config = DecompositionConfig(max_speakers=4)
    undercounted = engine._select_final_candidates(
        [candidate(5.2), candidate(4.1), candidate(2.2), candidate(0.7)], 2
    )
    empty = engine._select_final_candidates([], 2)

    assert [item.duration for item in pruned] == [5.2, 0.96]
    assert [item.duration for item in strong_pair] == [6.8, 5.3]
    assert [item.duration for item in weak_fragment] == [9.8]
    assert [item.duration for item in explicit_one] == [6.8]
    assert [item.duration for item in undercounted] == [5.2, 4.1, 2.2]
    assert empty == []


def test_blind_discovery_can_exceed_diarization_count_with_strong_tracks() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=4,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 5.0, 0),
                DiarizationSegment(5.0, 9.0, 1),
            ),
            num_speakers=2,
        )
    )
    engine._diarization_prototypes = lambda mixture, diarization: {
        0: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    call_count = 0
    durations = [5.0, 4.0, 2.5, 2.0]

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        index = call_count - 1
        return _SpeechCandidate(
            audio=audio,
            clips=((float(index * 4), float(index * 4 + durations[index]), 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    def extract(samples: np.ndarray, reference=None):
        nonlocal call_count
        call_count += 1
        time = np.arange(len(samples), dtype=np.float32) / 16000.0
        frequency = 110.0 * call_count
        return (0.001 * np.sin(2.0 * np.pi * frequency * time)).astype(
            np.float32
        )

    engine._extractor = SimpleNamespace(extract=extract)
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = analyze
    engine._has_unresolved_speech = lambda residual: call_count < 4
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    mixture = np.full(32000, 0.05, dtype=np.float32)

    candidates, _, _ = engine._extract_speech_tracks(mixture)

    assert call_count == 4
    assert len(candidates) == 4
    assert {candidate.cluster_id for candidate in candidates} == {0, 1, 2, 3}


def test_blind_peeling_subtracts_accepted_audio_instead_of_full_proposal() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    checks = 0

    def unresolved(residual: np.ndarray) -> bool:
        nonlocal checks
        checks += 1
        return checks == 1

    engine._has_unresolved_speech = unresolved
    proposed = np.full(16000, 0.2, dtype=np.float32)
    accepted = proposed.copy()
    accepted[:8000] = 0.0
    engine._extractor = SimpleNamespace(
        extract=lambda samples, reference=None: proposed
    )
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio=accepted,
        clips=((0.5, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=(origin,),
    )
    mixture = np.full(16000, 0.5, dtype=np.float32)

    candidates, residual, _ = engine._extract_speech_tracks(mixture)

    assert len(candidates) == 1
    # Proposal was rejected in the first half, so that region must remain in
    # the residual for a later blind pass.
    assert np.allclose(residual[:8000], mixture[:8000])
    assert np.allclose(residual[8000:], mixture[8000:] - proposed[8000:])


def test_blind_peeling_falls_back_to_residual_vad_anchor() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=2,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    engine._has_unresolved_speech = lambda residual: True
    anchor = SimpleNamespace(start_sample=0, end_sample=16000)
    engine._segmenter = SimpleNamespace(
        segments=lambda audio, rate: [anchor]
    )
    calls: list[np.ndarray | None] = []
    proposed = np.full(16000, 0.1, dtype=np.float32)

    def extract(samples: np.ndarray, reference=None):
        calls.append(None if reference is None else reference)
        return proposed

    def analyze(audio: np.ndarray, origin: str):
        if reference_is_none(calls):
            return None
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    def reference_is_none(history: list[np.ndarray | None]) -> bool:
        return bool(history and history[-1] is None)

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = analyze

    candidates, _, _ = engine._extract_speech_tracks(
        np.full(16000, 0.3, dtype=np.float32)
    )

    assert len(calls) == 2
    assert calls[0] is None
    assert calls[1] is not None
    assert len(candidates) == 1
    assert candidates[0].origins == ("voxlock:residual_anchor",)


def test_known_identity_mapping_uses_selected_model_threshold() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=1: [
            {
                "score": 0.44,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            }
        ]
    )
    candidate = SimpleNamespace(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        speaker_id=None,
        display_name=None,
        identity_score=None,
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id == "alice"
    assert candidate.identity_score == 0.44


def test_extraction_uses_only_reliable_diarization_segments() -> None:
    reliable = DiarizationSegment(0.0, 2.0, 0, confidence=0.8)
    reassigned = DiarizationSegment(2.0, 2.4, 0, confidence=-2.0)
    diarization = DiarizationResult(
        segments=(reliable, reassigned),
        reliable_segments=(reliable,),
        num_speakers=2,
        clustering={"kept_embeddings": 6, "reassigned_embeddings": 1},
    )

    extraction = Decomposer._extraction_diarization(diarization)

    assert extraction is not None
    assert extraction.segments == (reliable,)
    assert extraction.num_speakers == 2
    assert extraction.clustering == diarization.clustering
    assert Decomposer._extraction_diarization(None) is None


def test_known_identity_mapping_withholds_close_candidates() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=2: [
            {
                "score": 0.58,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            },
            {
                "score": 0.55,
                "threshold": None,
                "speaker_id": "bob",
                "display_name": "Bob",
            },
        ]
    )
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id is None
    assert candidate.display_name is None
    assert candidate.identity_score is None
    assert candidate.identity_ambiguous is True


def test_speech_track_models_report_actual_diarization_embedding() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(diarization_embedding="eres2net_base")
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == (
        "pyannote-segmentation-3.0",
        "eres2net_base",
        "voxlock",
    )


def test_sepformer_tracks_are_reported_as_blind_separated_stems() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:sepformer_3mix",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("sepformer-libri3mix", "eres2net_base")
    assert tracks[0].render_mode.value == "separated_stem"
    assert "blind source separated" in tracks[0].notes


def test_ambiguous_identity_is_visible_in_track_notes() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
        identity_ambiguous=True,
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].speaker_id is None
    assert tracks[0].identity_score is None
    assert "identity withheld: top candidates are too close" in tracks[0].notes


def test_blind_extraction_records_voiceprint_model_used_for_analysis() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        voiceprint_model="wespeaker_en_r34_lm"
    )
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("voxlock", "wespeaker_en_r34_lm")


def test_sepformer_frontend_keeps_only_active_blind_streams() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate

    first = np.zeros(1600, dtype=np.float32)
    first[:400] = 1.0
    first[400:800] = -1.0
    second = np.zeros(1600, dtype=np.float32)
    second[800:1200] = 1.0
    second[1200:] = -1.0
    inactive = np.tile(np.array([1.0, -1.0], dtype=np.float32), 800)
    mixture = first + second
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (inactive, first, second),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = np.array(
            [np.dot(audio, first), np.dot(audio, second)], dtype=np.float32
        )
        if float(np.linalg.norm(embedding)) <= 1e-12:
            embedding = np.array([0.0, 1.0], dtype=np.float32)
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    residual, candidates, _, covered, fallbacks, echo_collapse = (
        engine._separate_initial_speakers(
            mixture,
            prototypes={},
            diarization_cluster_ids=set(),
            estimated_target=2,
            next_cluster_id=0,
        )
    )

    assert len(candidates) == 2
    assert all(item.origins == ("sepformer:sepformer_3mix",) for item in candidates)
    assert covered == set()
    assert fallbacks == 0
    assert echo_collapse is False
    assert float(np.max(np.abs(residual))) < 1e-5


def test_sepformer_merges_delayed_echo_masks_when_count_is_unknown() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate

    direct = np.sin(np.linspace(0.0, 113.0, 16000)).astype(np.float32)
    delay = 1600
    echo = np.zeros_like(direct)
    echo[delay:] = 0.6 * direct[:-delay]
    mixture = direct + echo
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (direct, echo, np.zeros_like(direct)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    residual, candidates, _, _, _, echo_collapse = (
        engine._separate_initial_speakers(
            mixture,
            prototypes={},
            diarization_cluster_ids=set(),
            estimated_target=2,
            next_cluster_id=0,
        )
    )

    assert echo_collapse is True
    assert len(candidates) == 1
    assert float(np.max(np.abs(residual))) < 1e-4


def test_sepformer_keeps_similar_speakers_without_delayed_echo() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=8,
        enable_blind_speaker_separation=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    first = np.tile(np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32), 400)
    second = np.tile(np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32), 400)
    mixture = first + second
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (first, second, np.zeros_like(first)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = (
            np.array([1.0, 0.0], dtype=np.float32)
            if float(np.dot(audio, first)) >= float(np.dot(audio, second))
            else np.array([0.85, 0.5268], dtype=np.float32)
        )
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_candidate = analyze

    _, candidates, _, _, _, echo_collapse = (
        engine._separate_initial_speakers(
            mixture,
            prototypes={},
            diarization_cluster_ids=set(),
            estimated_target=2,
            next_cluster_id=0,
        )
    )

    assert echo_collapse is False
    assert len(candidates) == 2


def test_continuous_sepformer_stem_is_not_vad_masked() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(continuous_sepformer_stems=True)
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._semantic = None
    engine._embedder = SimpleNamespace(
        embed=lambda samples, rate: np.array([1.0, 0.0], dtype=np.float32)
    )
    engine._segmenter = SimpleNamespace(
        segments=lambda *args: (_ for _ in ()).throw(
            AssertionError("continuous stems must not be VAD masked")
        )
    )
    audio = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)

    candidate = engine._analyze_separated_stem(
        audio, "sepformer:sepformer_3mix"
    )

    assert candidate is not None
    assert np.array_equal(candidate.audio, audio)
    assert candidate.clips == ((0.0, 0.1, 1.0),)


def test_sepformer_residual_pass_keeps_only_novel_speakers() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    t = np.arange(1600, dtype=np.float32) / 16000.0
    known = np.sin(2 * np.pi * 180.0 * t).astype(np.float32)
    novel = np.sin(2 * np.pi * 310.0 * t).astype(np.float32)
    residual = known + novel
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: (known, novel, np.zeros_like(novel)),
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = np.array(
            [np.dot(audio, known), np.dot(audio, novel)], dtype=np.float32
        )
        if float(np.linalg.norm(embedding)) <= 1e-12:
            embedding = np.array([1.0, 0.0], dtype=np.float32)
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze
    existing = _SpeechCandidate(
        audio=known,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:sepformer_3mix",),
        cluster_id=0,
    )
    candidates = [existing]
    prototypes = {0: existing.embedding}

    updated, result, _, _, _ = engine._recover_speakers_with_sepformer(
        residual,
        candidates,
        prototypes,
        {0},
        1,
    )

    assert len(result) == 2
    assert result[1].origins == ("sepformer:residual_pass",)
    assert float(np.linalg.norm(updated)) < float(np.linalg.norm(residual))


def test_windowed_sepformer_clusters_and_stitches_across_chunks() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    starts = (0, 6 * 16000, 9 * 16000)
    mixture = tones[0] + tones[1] + tones[2]
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(
                np.dot(
                    audio,
                    np.exp(-2j * np.pi * frequency * time),
                )
            )
            for frequency in frequencies
        ]
        index = int(np.argmax(projections))
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9
    assert all(candidate.origins == ("sepformer:windowed_3mix",) for candidate in candidates)
    assert all(candidate.clips == ((0.0, 17.0, 0.9),) for candidate in candidates)
    assigned = {int(np.argmax(candidate.embedding)) for candidate in candidates}
    assert assigned == {0, 1, 2}


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        (
            {
                "full_count": 2,
                "windowed_count": 2,
                "diarization_count": 2,
                "residual_ratio": 0.3,
                "windowed_silhouette": 0.8,
            },
            False,
        ),
        (
            {
                "full_count": 6,
                "windowed_count": 8,
                "diarization_count": 6,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.4,
            },
            True,
        ),
        (
            {
                "full_count": 4,
                "windowed_count": 4,
                "diarization_count": 4,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.6,
            },
            False,
        ),
        (
            {
                "full_count": 4,
                "windowed_count": 3,
                "diarization_count": 3,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.7,
            },
            True,
        ),
    ],
)
def test_windowed_separation_selection_policy(
    kwargs: dict[str, object], expected: bool
) -> None:
    assert Decomposer._should_use_windowed_separation(**kwargs) is expected


def test_windowed_multiscale_selection_balances_recall_and_silhouette() -> None:
    def candidate() -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=np.ones(1600, dtype=np.float32),
            clips=((0.0, 0.1, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
        )

    candidates, silhouette = Decomposer._select_windowed_result(
        [
            ([candidate()], 0.35),
            ([candidate(), candidate(), candidate()], 0.3),
            ([candidate(), candidate()], 0.2),
        ],
        max_speakers=8,
    )

    assert len(candidates) == 3
    assert silhouette == 0.3
    clear, clear_silhouette = Decomposer._select_windowed_result(
        [([candidate()], 0.9), ([candidate(), candidate(), candidate()], 0.2)],
        max_speakers=8,
    )
    assert len(clear) == 1
    assert clear_silhouette == 0.9
    assert Decomposer._select_windowed_result([], max_speakers=8) == ([], 0.0)


@pytest.mark.parametrize(
    "count,silhouette,max_speakers,expected",
    [
        (6, 0.23, 8, True),
        (5, 0.44, 8, True),
        (7, 0.46, 8, False),
        (8, 0.38, 8, False),
        (4, 0.62, 8, False),
    ],
)
def test_short_window_retry_is_limited_to_weak_low_count_results(
    count: int,
    silhouette: float,
    max_speakers: int,
    expected: bool,
) -> None:
    assert (
        Decomposer._should_retry_short_windows(
            count, silhouette, max_speakers
        )
        is expected
    )


@pytest.mark.parametrize(
    "counts,expected",
    [
        ([3, 4, 5, 5], True),
        ([3, 4, 5, 6], False),
        ([8], False),
        ([], False),
    ],
)
def test_dense_overlap_window_only_runs_when_all_scales_remain_small(
    counts: list[int], expected: bool
) -> None:
    assert Decomposer._should_try_dense_overlap_window(counts) is expected


@pytest.mark.parametrize("residual_scale", [0.0, 1.0])
def test_sepformer_fourth_speaker_gates_trailing_voxlock_by_residual_energy(
    residual_scale: float,
) -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=6,
        enable_blind_speaker_discovery=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(1.0, 2.0, 1),
            ),
            num_speakers=5,
        )
    )
    engine._diarization_prototypes = lambda mixture, diarization: {}
    engine._blind_separator = SimpleNamespace(num_sources=3)
    base_audio = np.full(1600, 0.1, dtype=np.float32)

    def candidate(index: int, origin: str) -> _SpeechCandidate:
        return _SpeechCandidate(
            audio=base_audio.copy(),
            clips=((0.0, 0.1, 0.9),),
            embedding=np.eye(6, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    first_three = [
        candidate(index, "sepformer:sepformer_3mix") for index in range(3)
    ]
    fourth = candidate(3, "sepformer:residual_pass")
    engine._separate_initial_speakers = lambda *args: (
        base_audio.copy(),
        list(first_three),
        3,
        set(),
        0,
        False,
    )
    engine._recover_speakers_with_sepformer = lambda *args: (
        base_audio.copy() * residual_scale,
        [*first_three, fourth],
        4,
        set(),
        0,
    )
    fifth_audio = np.concatenate(
        [np.ones(800, dtype=np.float32), -np.ones(800, dtype=np.float32)]
    )
    extract_calls = 0

    def extract(*args, **kwargs) -> np.ndarray:
        nonlocal extract_calls
        extract_calls += 1
        if residual_scale == 0.0:
            raise AssertionError(
                "VoxLock must stop when residual recovery leaves little energy"
            )
        return fifth_audio

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio=np.asarray(audio, dtype=np.float32),
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=(origin,),
    )
    unresolved_calls = 0

    def has_unresolved_speech(residual: np.ndarray) -> bool:
        nonlocal unresolved_calls
        unresolved_calls += 1
        return unresolved_calls == 1

    engine._has_unresolved_speech = has_unresolved_speech
    engine._align_blind_candidate = lambda item, *args: (item, None, None)
    engine._segmenter = SimpleNamespace(segments=lambda *args: [])

    candidates, _, _ = engine._extract_speech_tracks(base_audio)

    assert extract_calls == int(residual_scale > 0.0)
    assert len(candidates) == 4 + int(residual_scale > 0.0)
    assert candidates[3].origins == ("sepformer:residual_pass",)


def test_crosstalk_gate_removes_low_consistency_region() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        extraction_consistency_threshold=0.35,
        extraction_consistency_margin=0.05,
        enable_crosstalk_gating=True,
    )
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
    )
    decomposer._embedder = _FrequencyEmbedder()
    audio = np.concatenate(
        [_tone(220, 0.12, 2.0), _tone(440, 0.12, 2.0)]
    )
    candidate = _SpeechCandidate(
        audio=audio,
        clips=((0.0, 2.0, 0.95), (2.0, 4.0, 0.90)),
        embedding=np.array([0.2, 0.98], dtype=np.float32),
        confidence=0.95,
        origins=("diarization:0+voxlock",),
        cluster_id=0,
        cluster_similarity=0.80,
        competitor_similarity=0.20,
    )

    gated = decomposer._gate_candidate_regions(
        candidate,
        np.array([1.0, 0.0], dtype=np.float32),
        [np.array([0.0, 1.0], dtype=np.float32)],
    )

    assert gated is not None
    assert gated.cluster_id == 0
    assert gated.duration == pytest.approx(2.0, abs=0.05)
    assert gated.crosstalk_gated_seconds == pytest.approx(2.0, abs=0.05)
    assert gated.clips[0][0] == pytest.approx(0.0, abs=0.02)
    assert gated.clips[-1][1] <= 2.02
    assert float(np.max(np.abs(gated.audio[32000:]))) == 0.0
    assert gated.embedding[0] > 0.98
    assert gated.cluster_similarity == 0.80


def test_crosstalk_gate_rejects_track_when_no_region_matches_target() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
    )
    decomposer._embedder = _FrequencyEmbedder()
    candidate = _SpeechCandidate(
        audio=_tone(440, 0.12, 2.0),
        clips=((0.0, 2.0, 0.9),),
        embedding=np.array([0.0, 1.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
    )

    assert (
        decomposer._gate_candidate_regions(
            candidate,
            np.array([1.0, 0.0], dtype=np.float32),
            [np.array([0.0, 1.0], dtype=np.float32)],
        )
        is None
    )


def test_extraction_consistency_gates_crosstalk_in_final_track() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_discovery=False,
        enable_crosstalk_gating=True,
        enforce_extraction_consistency=True,
        extraction_consistency_threshold=0.35,
        extraction_consistency_margin=0.05,
        diarization_boundary_padding_seconds=0.0,
    )
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=True,
    )
    decomposer._embedder = _FrequencyEmbedder()
    decomposer._semantic = None
    decomposer._gallery = None
    decomposer._gallery_warning = ""
    target = _tone(220, 0.12, 3.0)
    silence = np.zeros(3200, dtype=np.float32)
    rival = _tone(440, 0.03, 1.0)
    mixture = np.concatenate([target, silence, rival])

    def vad(audio: np.ndarray, sample_rate: int):
        return [
            SimpleNamespace(start_sample=0, end_sample=48000),
            SimpleNamespace(start_sample=51200, end_sample=67200),
        ]

    decomposer._segmenter = SimpleNamespace(segments=vad)
    decomposer._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(DiarizationSegment(0.0, 4.2, 0),),
            num_speakers=1,
        )
    )
    decomposer._extractor = SimpleNamespace(
        extract=lambda samples, reference=None: samples.copy()
    )

    candidates, residual, warnings = decomposer._extract_speech_tracks(mixture)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.cluster_id == 0
    assert candidate.duration == pytest.approx(3.0, abs=0.08)
    assert candidate.crosstalk_gated_seconds == pytest.approx(1.0, abs=0.08)
    assert candidate.clips[-1][1] <= 3.03
    assert "extraction_cluster_mismatch:1" not in warnings
    assert float(np.sqrt(np.mean(residual[:46000] ** 2))) < 0.005
