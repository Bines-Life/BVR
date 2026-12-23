"""Internal data structures used across decomposition stages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..separation import DiarizationResult
from ..soundscape import SoundscapeFrame
from ..timeline import RenderMode, TimelineClip, TrackKind


@dataclass
class _SpeechCandidate:
    audio: np.ndarray
    clips: tuple[tuple[float, float, float], ...]
    embedding: np.ndarray
    confidence: float
    origins: tuple[str, ...]
    speaker_id: str | None = None
    display_name: str | None = None
    identity_score: float | None = None
    identity_ambiguous: bool = False
    cluster_id: int | None = None
    cluster_similarity: float | None = None
    competitor_similarity: float | None = None
    crosstalk_gated_seconds: float = 0.0
    window_evidence: float | None = None
    window_support: int | None = None
    cluster_silhouette: float | None = None
    window_diagnostics: tuple[str, ...] = ()
    identity_model: str | None = None
    identity_needs_vad: bool = False

    @property
    def start(self) -> float:
        return self.clips[0][0] if self.clips else 0.0

    @property
    def duration(self) -> float:
        return sum(end - start for start, end, _ in self.clips)


@dataclass(frozen=True)
class _WindowedSpeakerStem:
    start_sample: int
    end_sample: int
    chunk_id: int
    audio: np.ndarray
    embedding: np.ndarray
    score: float
    relative_score: float
    confidence: float
    active_intervals: tuple[tuple[float, float], ...]
    active_seconds: float


@dataclass(frozen=True)
class _RenderedTrack:
    track_id: str
    kind: TrackKind
    label: str
    audio: np.ndarray
    render_mode: RenderMode
    clips: tuple[TimelineClip, ...]
    confidence: float = 1.0
    speaker_id: str | None = None
    display_name: str | None = None
    identity_score: float | None = None
    models: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ClassifiedVocalRegion:
    start: float
    end: float
    kind: str
    confidence: float
    speech_probability: float
    music_probability: float
    singing_probability: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class _MusicFirstState:
    vocals_scaled: np.ndarray
    accompaniment_scaled: np.ndarray
    vocal_music_intervals: tuple[tuple[float, float], ...]
    music_intervals: tuple[tuple[float, float], ...]
    unclassified_intervals: tuple[tuple[float, float], ...]
    mixture_frames: tuple[SoundscapeFrame, ...]
    vocal_music_confidence: float
    music_confidence: float
    reconstruction_error: float
    route: str
    speech_turns: int
    background_models: tuple[str, ...]
    overlap_residual_ratio: float | None = None
    unresolved_overlap: bool = False
    conservative_embedding_fallbacks: int = 0
    singing_rendered: np.ndarray | None = None
    transferred_singing_intervals: tuple[tuple[float, float], ...] = ()
    speech_intervals: tuple[tuple[float, float], ...] = ()
    verified_overlap_intervals: tuple[tuple[float, float], ...] = ()
    spatial_overlap_intervals: tuple[tuple[float, float], ...] = ()
    accompaniment_reference_residual: np.ndarray | None = None
    soundtrack_turn_intervals: tuple[tuple[float, float], ...] = ()
    soundtrack_projection_intervals: tuple[tuple[float, float], ...] = ()
    soundtrack_rejected_turns: int = 0
    soundtrack_background_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_partial_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_completed_dialogue: tuple[tuple[float, float], ...] = ()
    soundtrack_faint_turns: tuple[tuple[float, float], ...] = ()
    soundtrack_singing_from_background: tuple[tuple[float, float], ...] = ()
    soundtrack_singing_from_speech: tuple[tuple[float, float], ...] = ()
    soundtrack_sung_tails: tuple[tuple[float, float], ...] = ()
    soundtrack_residual_copies: tuple[tuple[float, float], ...] = ()
    soundtrack_returned_words: tuple[tuple[float, float], ...] = ()
    soundtrack_role_models: tuple[str, ...] = ()


@dataclass
class _ConventionalState:
    """Mutable working state for one conventional speech-extraction pass."""

    mixture_scaled: np.ndarray
    residual: np.ndarray
    candidates: list[_SpeechCandidate]
    warnings: list[str]
    diarization: DiarizationResult | None
    estimated_target: int
    target_count: int
    reference_diarization: DiarizationResult | None
    prototypes: dict[int, np.ndarray]
    diarization_cluster_ids: set[int]
    next_cluster_id: int
    covered_clusters: set[int]
    mismatch_rejections: int
    crosstalk_fallbacks: int
    frontend_candidates: list[_SpeechCandidate]
    allow_voxlock_residual: bool
    prefer_diarization_extraction: bool
    using_windowed_separation: bool = False
