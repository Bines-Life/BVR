from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.audio import MasterAudio
from bvr.config import EngineConfig
from bvr.decomposer import (
    Decomposer,
    DecompositionConfig,
    _add_isolated_quiet_speech_activity,
    _ClassifiedVocalRegion,
    _classify_vocal_regions,
    _detect_vocal_activity,
    _fade_regions,
    _fit_music_stems,
    _mask_music_first_turn,
    _MusicFirstState,
    _normalized_with_gain,
    _pad_classified_vocal_regions,
    _resample_to_master,
    _similarity_speaker_groups,
    _SpeechCandidate,
    _split_music_first_speech_regions,
)
from bvr.errors import BvrError
from bvr.separation import DiarizationResult, DiarizationSegment
from bvr.soundscape import SoundscapeFrame
from bvr.timeline import TrackKind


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
    raw = DiarizationSegment(0.0, 2.4, 0, confidence=0.8)
    diarization = DiarizationResult(
        segments=(reliable, reassigned),
        reliable_segments=(reliable,),
        raw_segments=(raw,),
        num_speakers=2,
        clustering={"kept_embeddings": 6, "reassigned_embeddings": 1},
    )

    extraction = Decomposer._extraction_diarization(diarization)

    assert extraction is not None
    assert extraction.segments == (reliable,)
    assert extraction.reliable_segments == (reliable,)
    assert extraction.raw_segments == (raw,)
    assert extraction.num_speakers == 2
    assert extraction.clustering == diarization.clustering
    assert Decomposer._extraction_diarization(None) is None


def test_long_unknown_two_speaker_prefers_raw_diarization_references() -> None:
    sample_rate = 16000
    duration = 30.0
    mixture = np.zeros(round(duration * sample_rate), dtype=np.float32)
    for start, end, frequency in (
        (1.0, 1.8, 220.0),
        (2.0, 5.0, 440.0),
    ):
        first = round(start * sample_rate)
        last = round(end * sample_rate)
        mixture[first:last] = _tone(
            frequency, 0.1, (last - first) / sample_rate
        )
    raw = (
        DiarizationSegment(1.0, 1.8, 0),
        DiarizationSegment(2.0, 5.0, 1),
    )
    reliable = (
        DiarizationSegment(0.0, 1.9, 0),
        DiarizationSegment(0.0, 5.25, 1),
    )

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=False,
        num_speakers=-1,
        max_speakers=8,
        min_speaker_track_seconds=0.3,
    )
    engine.sample_rate = sample_rate
    engine._engine_config = EngineConfig(auto_download=False)
    engine._embedder = _FrequencyEmbedder()
    engine._semantic = None
    engine._gallery = None
    engine._diarizer = SimpleNamespace(
        process=lambda audio, rate: DiarizationResult(
            segments=reliable,
            reliable_segments=reliable,
            raw_segments=raw,
            num_speakers=2,
        )
    )
    reference_frequencies: list[float] = []

    def extract(samples: np.ndarray, reference=None) -> np.ndarray:
        assert reference is not None
        embedding = engine._embedder.embed(reference, sample_rate)
        frequency = 220.0 if embedding[0] > embedding[1] else 440.0
        reference_frequencies.append(frequency)
        return _tone(frequency, 0.05, len(samples) / sample_rate)

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        embedding = engine._embedder.embed(audio[:sample_rate], sample_rate)
        frequency = 220.0 if embedding[0] > embedding[1] else 440.0
        clips = (
            ((1.0, 1.8, 0.9),)
            if frequency == 220.0
            else ((2.0, 5.0, 0.9),)
        )
        return _SpeechCandidate(
            audio=audio,
            clips=clips,
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = analyze
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: pytest.fail(
            "long unknown two-speaker route must not invoke SepFormer"
        ),
    )

    candidates, residual, warnings = engine._extract_speech_tracks(mixture)

    assert reference_frequencies == [220.0, 440.0]
    assert warnings == []
    assert len(candidates) == 2
    assert [candidate.origins for candidate in candidates] == [
        ("diarization:0+voxlock",),
        ("diarization:1+voxlock",),
    ]
    assert residual.shape == mixture.shape


@pytest.mark.parametrize(
    "duration,num_speakers",
    [
        (12.0, -1),
        (30.0, 2),
    ],
)
def test_sepformer_route_remains_for_short_or_explicit_two_speaker_inputs(
    duration: float, num_speakers: int
) -> None:
    sample_rate = 16000
    mixture = np.full(round(duration * sample_rate), 0.05, dtype=np.float32)
    diarization = DiarizationResult(
        segments=(
            DiarizationSegment(0.0, 2.0, 0),
            DiarizationSegment(2.0, 4.0, 1),
        ),
        num_speakers=2,
    )
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=False,
        num_speakers=num_speakers,
        max_speakers=8,
    )
    engine.sample_rate = sample_rate
    engine._engine_config = EngineConfig(auto_download=False)
    engine._embedder = _FrequencyEmbedder()
    engine._semantic = None
    engine._gallery = None
    engine._diarizer = SimpleNamespace(
        process=lambda audio, rate: diarization
    )
    engine._extractor = SimpleNamespace(
        extract=lambda *args, **kwargs: pytest.fail(
            "diarization fallback must not replace SepFormer"
        )
    )
    engine._blind_separator = SimpleNamespace(num_sources=3)
    initial_calls = 0

    def separate_initial(
        samples,
        prototypes,
        diarization_cluster_ids,
        estimated_target,
        next_cluster_id,
    ):
        nonlocal initial_calls
        initial_calls += 1
        candidates = [
            _SpeechCandidate(
                audio=np.zeros_like(samples),
                clips=((index * 2.0, index * 2.0 + 2.0, 0.9),),
                embedding=np.eye(2, dtype=np.float32)[index],
                confidence=0.9,
                origins=("sepformer:sepformer_3mix",),
                cluster_id=index,
            )
            for index in range(2)
        ]
        return samples.copy(), candidates, 2, set(), 0, False

    engine._separate_initial_speakers = separate_initial

    candidates, _, _ = engine._extract_speech_tracks(mixture)

    assert initial_calls == 1
    assert len(candidates) == 2
    assert all(
        candidate.origins == ("sepformer:sepformer_3mix",)
        for candidate in candidates
    )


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


def test_sepformer_does_not_expand_single_speaker_estimate_without_strong_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    rng = np.random.default_rng(20261217)
    stems = tuple(
        rng.normal(size=16000).astype(np.float32) for _ in range(3)
    )
    mixture = stems[0] + stems[1] + stems[2]
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: stems,
    )
    monkeypatch.setattr(
        Decomposer,
        "_lagged_waveform_correlation",
        classmethod(lambda cls, first, second, sample_rate: 0.0),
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

    _, candidates, _, _, _, echo_collapse = (
        engine._separate_initial_speakers(
            mixture,
            prototypes={},
            diarization_cluster_ids=set(),
            estimated_target=1,
            next_cluster_id=0,
        )
    )

    assert echo_collapse is False
    assert len(candidates) == 1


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


def test_windowed_sepformer_aligns_stem_polarity_before_stitching() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    mixture = tones[0] + tones[1]
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        first = tones[0][start : start + len(segment)]
        if call == 3:
            first = -first
        return first, tones[1][start : start + len(segment)], np.zeros_like(segment)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(2, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 2
    for candidate in candidates:
        active = candidate.audio
        assert float(np.sqrt(np.mean(active**2))) > 0.04
        index = int(np.argmax(candidate.embedding))
        correlation = float(
            np.dot(
                active.astype(np.float64),
                tones[index].astype(np.float64),
            )
        )
        assert correlation > 0.0


def test_windowed_sepformer_replaces_redundant_tail_window() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 26.1) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        round(18.1 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(
            tone[start : start + len(segment)] for tone in tones
        )

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 4
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_redundant_tail_with_short_context() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 14.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        round(6.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(
            tone[start : start + len(segment)] for tone in tones
        )

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_distinct_tail_window() -> None:
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 31.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        18 * 16000,
        round(23.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(
            tone[start : start + len(segment)] for tone in tones
        )

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 5
    assert len(candidates) == 3
    assert silhouette > 0.9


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
        (
            {
                "full_count": 3,
                "windowed_count": 4,
                "diarization_count": 1,
                "residual_ratio": 0.2,
                "windowed_silhouette": 0.0,
            },
            False,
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
    weak_extra, weak_silhouette = Decomposer._select_windowed_result(
        [
            ([candidate()], 0.35),
            ([candidate(), candidate(), candidate()], 0.0),
        ],
        max_speakers=8,
    )
    assert len(weak_extra) == 1
    assert weak_silhouette == 0.35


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


class _ThreeBandEmbedder:
    """Map 220/440/660 Hz test tones to three orthogonal speakers."""

    def __init__(self) -> None:
        self.max_accompaniment_ratio = 0.0
        self.min_accompaniment_ratio = float("inf")

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float64)
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        accompaniment_index = int(np.argmin(np.abs(frequencies - 110.0)))
        self.max_accompaniment_ratio = max(
            self.max_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        self.min_accompaniment_ratio = min(
            self.min_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        peak = float(frequencies[int(np.argmax(spectrum))])
        if peak < 300.0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if peak < 500.0:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _music_frames(duration: float = 8.0) -> list[SoundscapeFrame]:
    frames: list[SoundscapeFrame] = []
    speech_ranges = ((0.0, 1.1), (1.5, 2.2), (2.8, 3.7), (6.9, 7.5))
    song_range = (4.5, 6.5)
    for index in range(round(duration / 0.25)):
        start = index * 0.25
        end = start + 0.25
        center = (start + end) / 2.0
        speech = any(left <= center <= right for left, right in speech_ranges)
        song = song_range[0] <= center <= song_range[1]
        frames.append(
            SoundscapeFrame(
                start=start,
                end=end,
                family="singing" if song else "music",
                confidence=0.95,
                speech_probability=0.95 if speech else 0.05,
                events=(("Speech" if speech else "Music", 0.95),),
                scores=(
                    ("music", 0.95),
                    ("singing", 0.95 if song else 0.01),
                ),
            )
        )
    return frames


def test_fit_music_stems_recovers_coefficients_and_rejects_degenerate_stems() -> None:
    speech = _tone(330.0, 0.12, 2.0)
    music = _tone(180.0, 0.08, 2.0)
    mixture = 0.8 * speech + 0.6 * music

    fitted = _fit_music_stems(mixture, speech, music)

    assert fitted is not None
    vocal_fit, accompaniment_fit, error = fitted
    np.testing.assert_allclose(vocal_fit, 0.8 * speech, atol=2e-6)
    np.testing.assert_allclose(accompaniment_fit, 0.6 * music, atol=2e-6)
    assert error < 1e-5
    assert _fit_music_stems(mixture, np.zeros_like(speech), music) is None


def test_vocal_activity_detector_keeps_close_speaker_turns_separate() -> None:
    sample_rate = 1000
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    accompaniment = np.full(4 * sample_rate, 0.1, dtype=np.float32)
    for start, end in ((0.0, 0.8), (1.1, 1.9), (2.3, 3.0)):
        vocals[round(start * sample_rate) : round(end * sample_rate)] = 0.2

    intervals = _detect_vocal_activity(vocals, accompaniment, sample_rate)

    assert len(intervals) == 3
    assert intervals[0][0] == pytest.approx(0.0, abs=0.06)
    assert intervals[0][1] < intervals[1][0]
    assert intervals[1][1] < intervals[2][0]
    assert intervals[2][1] <= 3.11


def test_quiet_speech_activity_recovers_only_isolated_strong_speech() -> None:
    sample_rate = 1000
    vocals = np.zeros(5 * sample_rate, dtype=np.float32)
    accompaniment = np.full(5 * sample_rate, 0.03, dtype=np.float32)
    for start, end in ((0.95, 1.10), (2.0, 2.25), (2.8, 2.95)):
        vocals[round(start * sample_rate) : round(end * sample_rate)] = 0.05
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=2.5,
            family="music",
            confidence=0.9,
            speech_probability=0.95,
            events=(("Speech", 0.95), ("Music", 0.9)),
            scores=(("music", 0.9), ("singing", 0.01)),
        ),
        SoundscapeFrame(
            start=2.5,
            end=3.5,
            family="music",
            confidence=0.9,
            speech_probability=0.10,
            events=(("Music", 0.9),),
            scores=(("music", 0.9), ("singing", 0.05)),
        ),
        SoundscapeFrame(
            start=3.5,
            end=5.0,
            family="music",
            confidence=0.9,
            speech_probability=0.02,
            events=(("Music", 0.9),),
            scores=(("music", 0.9), ("singing", 0.05)),
        ),
    ]

    activity = _add_isolated_quiet_speech_activity(
        [(0.0, 0.9), (4.0, 5.0)],
        vocals,
        accompaniment,
        frames,
        sample_rate,
    )

    assert any(start <= 2.0 and end >= 2.2 for start, end in activity)
    assert not any(start < 1.15 and end > 0.9 for start, end in activity)
    assert not any(start < 3.0 and end > 2.75 for start, end in activity)


def test_music_first_turn_projection_removes_correlated_accompaniment() -> None:
    speech = _tone(330.0, 0.12, 2.0)
    music = _tone(180.0, 0.08, 2.0)
    vocal_stem = speech + 0.1 * music

    masked, clean_slice, projection = _mask_music_first_turn(
        vocal_stem,
        music,
        16000,
        active_start=0.2,
        active_end=1.8,
        start=0.1,
        end=1.9,
        fade_ms=5.0,
    )

    assert projection == pytest.approx(0.1, abs=2e-3)
    active_music = music[round(0.2 * 16000) : round(1.8 * 16000)]
    active_clean = masked[round(0.2 * 16000) : round(1.8 * 16000)]
    numerator = float(np.dot(active_clean.astype(np.float64), active_music))
    denominator = float(np.linalg.norm(active_clean) * np.linalg.norm(active_music))
    assert abs(numerator / denominator) < 1e-4
    assert clean_slice.shape == (round((1.9 - 0.1) * 16000),)


def test_music_first_split_recovers_speaker_change_at_energy_valley() -> None:
    sample_rate = 16000
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    vocals[: 2 * sample_rate] = _tone(220.0, 0.15, 2.0)
    vocals[round(2.15 * sample_rate) :] = _tone(440.0, 0.15, 1.85)
    accompaniment = _tone(110.0, 0.04, 4.0)
    region = _ClassifiedVocalRegion(
        start=0.0,
        end=4.0,
        kind="speech",
        confidence=0.95,
        speech_probability=0.95,
        music_probability=0.9,
        singing_probability=0.01,
    )

    split = _split_music_first_speech_regions(
        [(region, 0.0, 4.0)],
        vocals,
        accompaniment,
        _ThreeBandEmbedder(),
        EngineConfig(
            auto_download=False,
            enable_denoiser=False,
            embedding_window_seconds=1.0,
            embedding_hop_seconds=0.5,
            use_full_context_embedding=False,
        ),
        sample_rate,
        similarity_threshold=0.5,
    )

    assert len(split) == 2
    assert split[0][1] == pytest.approx(0.0)
    assert split[0][2] == pytest.approx(2.075, abs=0.11)
    assert split[1][1] == pytest.approx(split[0][2])
    assert split[1][2] == pytest.approx(4.0)


def test_music_first_split_keeps_same_speaker_pause_together() -> None:
    sample_rate = 16000
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    vocals[: 2 * sample_rate] = _tone(220.0, 0.15, 2.0)
    vocals[round(2.15 * sample_rate) :] = _tone(220.0, 0.15, 1.85)
    accompaniment = _tone(110.0, 0.04, 4.0)
    region = _ClassifiedVocalRegion(
        start=0.0,
        end=4.0,
        kind="speech",
        confidence=0.95,
        speech_probability=0.95,
        music_probability=0.9,
        singing_probability=0.01,
    )

    split = _split_music_first_speech_regions(
        [(region, 0.0, 4.0)],
        vocals,
        accompaniment,
        _ThreeBandEmbedder(),
        EngineConfig(
            auto_download=False,
            enable_denoiser=False,
            embedding_window_seconds=1.0,
            embedding_hop_seconds=0.5,
            use_full_context_embedding=False,
        ),
        sample_rate,
        similarity_threshold=0.5,
    )

    assert len(split) == 1
    assert split[0][1:] == (0.0, 4.0)


def test_vocal_region_classification_and_midpoint_padding_prevent_overlap() -> None:
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=1.0,
            family="music",
            confidence=0.9,
            speech_probability=0.9,
            events=(("Speech", 0.9),),
            scores=(("music", 0.9), ("singing", 0.01)),
        ),
        SoundscapeFrame(
            start=1.0,
            end=2.0,
            family="music",
            confidence=0.95,
            speech_probability=0.05,
            events=(("Music", 0.95),),
            scores=(("music", 0.95), ("singing", 0.8)),
        ),
    ]

    classified = _classify_vocal_regions(
        [(0.0, 1.0), (1.2, 2.0)],
        frames,
        speech_threshold=0.5,
        event_threshold=0.35,
    )
    padded = _pad_classified_vocal_regions(classified, padding=0.25, duration=3.0)

    assert [region.kind for region in classified] == ["speech", "vocal_music"]
    assert padded[0][2] == pytest.approx(padded[1][1])
    assert padded[0][1] == pytest.approx(0.0)
    assert padded[1][2] == pytest.approx(2.25)


def test_similarity_speaker_groups_merge_same_voice_without_fabricating_count() -> None:
    first_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    second_a = np.array([0.6, 0.8, 0.0, 0.0, 0.0], dtype=np.float32)
    first_b = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    second_b = np.array([0.0, 0.0, 0.62, 0.785, 0.0], dtype=np.float32)
    prompt = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    embeddings = [first_a, first_b, second_a, second_b, prompt]
    weights = [1.0, 0.7, 0.9, 0.8, 0.6]

    groups = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=0,
    )
    capped = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=1,
    )
    generous_target = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=5,
    )

    assert groups == [[0, 2], [1, 3], [4]]
    assert len(capped) == 1
    assert generous_target == groups


def test_music_first_route_groups_alternating_turns_and_reconstructs_exactly(
    monkeypatch,
) -> None:
    sample_rate = 16000
    duration = 8.0
    accompaniment = _tone(110.0, 0.06, duration)
    vocals = np.zeros(round(duration * sample_rate), dtype=np.float32)
    tone_specs = (
        (0.0, 1.1, 220.0),
        (1.5, 2.2, 440.0),
        (2.8, 3.7, 220.0),
        (4.5, 6.5, 550.0),
        (6.9, 7.5, 660.0),
    )
    for start, end, frequency in tone_specs:
        first = round(start * sample_rate)
        last = round(end * sample_rate)
        vocals[first:last] = _tone(frequency, 0.15, duration)[first:last]
    mixture = vocals + accompaniment

    class FakeMusic:
        calls = 0

        def separate(self, samples, rate):
            self.calls += 1
            return vocals + 0.1 * accompaniment, accompaniment.copy()

    frames = _music_frames(duration)
    monkeypatch.setattr(
        "bvr.decomposer.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: frames,
    )
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        enable_diarization=False,
        enable_target_extraction=False,
        enable_blind_speaker_separation=False,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    engine.sample_rate = sample_rate
    engine._engine_config = EngineConfig(
        auto_download=False,
        enable_denoiser=False,
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
        target_rms_dbfs=-20.0,
        peak_ceiling_dbfs=-1.0,
    )
    engine._music = FakeMusic()
    engine._semantic = object()
    engine._embedder = _ThreeBandEmbedder()
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.2, 0),
                DiarizationSegment(1.0, 2.2, 1),
            ),
            num_speakers=2,
            raw_segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(1.2, 2.2, 1),
            ),
        )
    )
    engine._gallery = None
    engine._extractor = None

    candidates, residual, warnings = engine._extract_speech_tracks(mixture)

    assert warnings == []
    assert len(candidates) == 3
    assert [len(candidate.clips) for candidate in candidates] == [2, 1, 1]
    assert candidates[0].clips[0][0] == pytest.approx(0.0)
    assert candidates[0].clips[0][1] < 1.25
    assert candidates[1].clips[0][0] < 1.55
    assert candidates[0].clips[1][0] > candidates[0].clips[0][1]
    assert candidates[0].embedding.argmax() == 0
    assert candidates[1].embedding.argmax() == 1
    assert candidates[2].embedding.argmax() == 2
    assert engine._embedder.min_accompaniment_ratio < 0.01
    assert candidates[0].audio[round(4.5 * sample_rate) : round(6.5 * sample_rate)].max() == 0
    state = engine._music_first_state
    assert state is not None
    assert state.route == "turn_grouping"
    assert len(state.vocal_music_intervals) == 1
    assert state.vocal_music_intervals[0][0] <= 4.51
    assert state.vocal_music_intervals[0][1] >= 6.49
    assert state.reconstruction_error < 1e-5
    rendered_speech = sum((candidate.audio for candidate in candidates), np.zeros_like(mixture))
    vocal_music = _fade_regions(
        state.vocals_scaled,
        sample_rate,
        state.vocal_music_intervals,
        fade_ms=5.0,
    )
    np.testing.assert_allclose(rendered_speech + vocal_music + residual, mixture, atol=3e-6)

    original_candidates = candidates
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.2, 0),
                DiarizationSegment(1.0, 2.2, 1),
            ),
            num_speakers=2,
            raw_segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(0.2, 2.2, 1),
            ),
        )
    )
    engine._extract_conventional_speech_tracks = lambda samples: (
        [original_candidates[0]],
        samples.copy(),
        [],
    )
    partial_candidates, _, partial_warnings = engine._extract_speech_tracks(mixture)

    assert len(partial_candidates) == 1
    assert "possible_unresolved_speech_in_background" in partial_warnings
    partial_state = engine._music_first_state
    assert partial_state is not None
    assert partial_state.route == "overlap_separation"
    assert partial_state.unresolved_overlap is True
    assert partial_state.overlap_residual_ratio is not None
    assert partial_state.overlap_residual_ratio > 0.3

    class _FailingEmbedder:
        def embed(self, samples, sample_rate):
            raise BvrError("声纹提取失败")

    engine._diarizer = None
    engine._embedder = _FailingEmbedder()
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        max_speakers=1,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    failed_candidates, _, failed_warnings = engine._extract_speech_tracks(mixture)

    assert len(failed_candidates) == 1
    assert failed_warnings == ["speech_turn_embedding_unavailable:4"]
    assert "embedding_unavailable_conservative_group" in failed_candidates[0].origins
    failed_state = engine._music_first_state
    assert failed_state is not None
    assert failed_state.conservative_embedding_fallbacks == 4

    class _FailFirstEmbedder:
        def __init__(self) -> None:
            self.inner = _ThreeBandEmbedder()
            self.calls = 0

        def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
            self.calls += 1
            if self.calls <= 2:
                raise BvrError("首轮声纹提取失败")
            return self.inner.embed(samples, sample_rate)

    engine._embedder = _FailFirstEmbedder()
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    mixed_candidates, _, mixed_warnings = engine._extract_speech_tracks(mixture)

    assert mixed_warnings == ["speech_turn_embedding_unavailable:1"]
    assert len(mixed_candidates) == 3
    fallback = next(
        candidate
        for candidate in mixed_candidates
        if "embedding_unavailable_conservative_group" in candidate.origins
    )
    assert len(fallback.clips) == 2
    assert [clip[0] for clip in fallback.clips] == sorted(
        clip[0] for clip in fallback.clips
    )
    assert fallback.start == pytest.approx(0.0)

    engine._extract_music_first_speech_tracks = lambda samples: None
    engine._extract_conventional_speech_tracks = lambda samples: (
        [],
        samples.copy(),
        [],
    )
    engine._extract_speech_tracks(mixture)
    assert engine._music_first_state is None


def test_music_first_background_reuses_fitted_stems_and_keeps_singing_track(
    monkeypatch,
) -> None:
    sample_rate = 16000
    duration = 10.0
    accompaniment = _tone(180.0, 0.06, duration)
    vocals = _tone(330.0, 0.01, duration)
    mixture = vocals + accompaniment
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=duration,
            family="music",
            confidence=0.95,
            speech_probability=0.05,
            events=(("Music", 0.95),),
            scores=(("music", 0.95), ("singing", 0.01)),
        )
    ]
    monkeypatch.setattr(
        "bvr.decomposer.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: frames,
    )
    state = _MusicFirstState(
        vocals_scaled=vocals,
        accompaniment_scaled=accompaniment,
        vocal_music_intervals=((1.0, 1.1),),
        music_intervals=((0.0, duration),),
        unclassified_intervals=(),
        mixture_frames=tuple(frames),
        vocal_music_confidence=0.9,
        music_confidence=0.95,
        reconstruction_error=0.01,
        route="turn_grouping",
        speech_turns=0,
        background_models=("spleeter", "audio-tagger"),
    )
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        event_window_seconds=1.0,
        event_hop_seconds=1.0,
        min_event_track_seconds=0.05,
        fade_ms=5.0,
    )
    engine.sample_rate = sample_rate
    engine._semantic = object()
    engine._extractor = None
    engine._music = SimpleNamespace(
        separate=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("pending fitted stems must be reused")
        )
    )
    engine._music_first_state = state

    tracks, warnings = engine._background_tracks(
        accompaniment, mixture, gain=1.0, duration=duration
    )

    by_id = {track.track_id: track for track in tracks}
    assert set(by_id) == {"background", "music", "music.vocals"}
    assert warnings == []
    assert by_id["music.vocals"].kind is TrackKind.MUSIC_VOCALS
    assert by_id["music.vocals"].clips[0].start_ms == 1000
    assert by_id["music.vocals"].clips[0].end_ms == 1100
    assert np.max(np.abs(by_id["music.vocals"].audio[: sample_rate - 10])) < 0.01
    assert by_id["music.vocals"].models == ("audio-tagger", "spleeter")
    np.testing.assert_allclose(by_id["background"].audio, accompaniment, atol=1e-7)

    monkeypatch.setattr(
        "bvr.decomposer.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: [
            SoundscapeFrame(
                start=0.0,
                end=duration,
                family="music",
                confidence=0.20,
                speech_probability=0.95,
                events=(("Speech", 0.95),),
                scores=(("music", 0.20), ("singing", 0.01)),
            )
        ],
    )
    _, speech_warnings = engine._background_tracks(
        accompaniment, mixture, gain=1.0, duration=duration
    )

    assert "possible_unresolved_speech_in_background" in speech_warnings

    monkeypatch.setattr(
        "bvr.decomposer.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: [
            SoundscapeFrame(
                start=0.0,
                end=2.0,
                family="music",
                confidence=0.20,
                speech_probability=0.95,
                events=(("Speech", 0.95),),
                scores=(("music", 0.20), ("singing", 0.01)),
            ),
            SoundscapeFrame(
                start=2.0,
                end=duration,
                family="music",
                confidence=0.95,
                speech_probability=0.05,
                events=(("Music", 0.95),),
                scores=(("music", 0.95), ("singing", 0.01)),
            ),
        ],
    )
    quiet_speech_residual = accompaniment.copy()
    quiet_speech_residual[: 2 * sample_rate] *= 0.002
    _, quiet_warnings = engine._background_tracks(
        quiet_speech_residual, mixture, gain=1.0, duration=duration
    )

    assert "possible_unresolved_speech_in_background" not in quiet_warnings
