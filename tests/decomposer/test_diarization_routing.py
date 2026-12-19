from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment

from .helpers import (
    _FrequencyEmbedder,
    _tone,
)


def test_known_identity_mapping_uses_selected_model_threshold() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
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
        mixture[first:last] = _tone(frequency, 0.1, (last - first) / sample_rate)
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
        clips = ((1.0, 1.8, 0.9),) if frequency == 220.0 else ((2.0, 5.0, 0.9),)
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
    engine._diarizer = SimpleNamespace(process=lambda audio, rate: diarization)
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
        candidate.origins == ("sepformer:sepformer_3mix",) for candidate in candidates
    )


def test_known_identity_mapping_withholds_close_candidates() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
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
    decomposer._identity_config = EngineConfig()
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
    assert "identity withheld: ambiguous gallery assignment" in tracks[0].notes


def test_near_tied_tracks_claiming_one_profile_both_stay_anonymous() -> None:
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig()
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
    engine._gallery = SimpleNamespace(
        search=lambda vector, top_k: [
            {
                "speaker_id": "alice",
                "display_name": "Alice",
                "threshold": None,
                "score": float(vector[0]),
            }
        ]
    )
    candidates = [
        _SpeechCandidate(np.zeros(1600), ((0, 0.1, 0.9),), np.array([score]), 0.9, ())
        for score in (0.87, 0.89)
    ]
    assert engine._assign_known_identities(candidates) == [
        "ambiguous_speaker_identities:2"
    ]
    assert all(c.speaker_id is None and c.identity_ambiguous for c in candidates)


def test_blind_extraction_records_voiceprint_model_used_for_analysis() -> None:
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(voiceprint_model="wespeaker_en_r34_lm")
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("voxlock", "wespeaker_en_r34_lm")
