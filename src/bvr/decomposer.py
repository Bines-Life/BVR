"""Timeline-based multitrack audio decomposition.

The decomposer preserves the decoded source as a master track, extracts each
speaker as an aligned mono stem, removes extracted speech from the mixture, and
labels/separates the remaining background into music, animal, environment, and
unknown regions.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.util import find_spec
from itertools import pairwise
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, find_peaks, resample_poly
from scipy.signal.windows import tukey

from .audio import (
    AudioInput,
    MasterAudio,
    load_audio,
    load_master_audio,
    normalize_level,
    peak_dbfs,
    remove_dc,
    rms_dbfs,
)
from .config import EngineConfig
from .embedding import (
    CamPlusEmbedder,
    extract_windows,
    l2_normalize,
    mean_pairwise_cosine,
    weighted_aggregate,
)
from .errors import BvrError, GalleryError, ModelError, ModelMismatchError
from .gallery import Gallery
from .models import ModelPaths, ensure_models
from .semantic import SemanticAssessor
from .separation import (
    DiarizationResult,
    DiarizationSegment,
    SepFormerSeparator,
    SherpaDiarizer,
    SpleeterSeparator,
    TargetSpeakerExtractor,
)
from .soundscape import (
    EventRegion,
    SoundscapeAnalyzer,
    SoundscapeFrame,
    smooth_and_merge_frames,
)
from .speaker_clustering import (
    SPEAKER_COUNT_MODES,
    PrototypeMatch,
    cluster_constrained_speaker_embeddings,
    match_to_prototypes,
)
from .timeline import (
    RenderMode,
    TimelineClip,
    TimelineProject,
    Track,
    TrackKind,
    merge_intervals,
)
from .vad import SileroSegmenter, SpeechSegment

_WINDOWED_SEPARATION_WINDOW_SECONDS = 8.0
_WINDOWED_SEPARATION_HOP_SECONDS = 6.0
_WINDOWED_MIN_TAIL_ADVANCE_SECONDS = 0.75
_WINDOWED_MIN_STEM_CORRELATION = 0.15
_WINDOWED_MIN_STEM_RMS_RATIO = 0.01
_WINDOWED_MIN_CLUSTER_SCORE = 0.5
_WINDOWED_WEIGHT_POWER = 32.0
_WINDOWED_RECALL_WEIGHT = 0.8
_WINDOWED_MIN_REPLACEMENT_SILHOUETTE = 0.10
_WINDOWED_DENSE_WINDOW_SECONDS = 4.0
_WINDOWED_DENSE_HOP_SECONDS = 1.0
_WINDOWED_DENSE_MAX_CANDIDATES = 5
_LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS = 24.0
_MUSIC_FIRST_VOCAL_WINDOW_SECONDS = 0.10
_MUSIC_FIRST_VOCAL_HOP_SECONDS = 0.05
_MUSIC_FIRST_VOCAL_MIN_DBFS = -42.0
_MUSIC_FIRST_VOCAL_RELATIVE_DB = -12.0
_MUSIC_FIRST_ACTIVITY_GAP_SECONDS = 0.10
_MUSIC_FIRST_RAW_ACTIVITY_SECONDS = 0.30
_MUSIC_FIRST_MIN_ACTIVITY_SECONDS = 0.35
_MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS = 0.15
_MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS = 0.15
_MUSIC_FIRST_ISOLATED_GUARD_SECONDS = 0.15
_MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD = 0.60
_MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS = 0.05
_MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS = 0.80
_MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS = 1.0
_MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO = 0.15
_MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR = 0.15
_MUSIC_FIRST_SPEAKER_SIMILARITY = 0.50
_MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS = 0.15
_MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO = 0.30
_MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS = 2.5
_MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS = 0.85
_MUSIC_FIRST_SPLIT_CONTEXT_SECONDS = 0.85
_MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS = 0.08
_MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS = 0.10
_MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS = 0.05
_MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS = 0.25
_MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB = 3.0
_MUSIC_FIRST_SPLIT_MAX_CANDIDATES = 12


@dataclass(frozen=True)
class DecompositionConfig:
    num_threads: int = 2
    provider: str = "cpu"
    auto_download: bool = True

    num_speakers: int = -1
    max_speakers: int = 8
    voiceprint_model: str = "eres2net_base"
    diarization_embedding: str = "eres2net_base"
    cluster_threshold: float = 0.5
    speaker_count_mode: str = "adaptive"
    min_speaker_eigengap: float = 0.01
    min_cluster_weight_ratio: float = 0.03
    min_solo_evidence_seconds: float = 1.0
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5
    diarization_boundary_padding_seconds: float = 0.25
    min_speaker_track_seconds: float = 0.6
    min_track_rms_dbfs: float = -40.0
    duplicate_similarity: float = 0.92
    duplicate_waveform_similarity: float = 0.40
    reference_seconds: float = 5.0
    use_full_context_embedding: bool = True
    enforce_extraction_consistency: bool = True
    extraction_consistency_threshold: float = 0.35
    extraction_consistency_margin: float = 0.05
    enable_crosstalk_gating: bool = True

    enable_diarization: bool = True
    enable_target_extraction: bool = True
    enable_blind_speaker_separation: bool = True
    continuous_sepformer_stems: bool = False
    enable_blind_speaker_discovery: bool = True
    enable_music_separation: bool = True
    enable_event_tracks: bool = True
    music_first_speaker_similarity: float = _MUSIC_FIRST_SPEAKER_SIMILARITY

    event_window_seconds: float = 2.0
    event_hop_seconds: float = 1.0
    event_threshold: float = 0.30
    min_event_track_seconds: float = 0.5
    event_target_rms_dbfs: float = -20.0
    event_peak_ceiling_dbfs: float = -1.0
    semantic_speech_threshold: float = 0.35
    fade_ms: float = 15.0
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.num_threads < 1:
            raise ValueError("num_threads must be positive")
        if self.max_speakers < 1:
            raise ValueError("max_speakers must be positive")
        if self.num_speakers != -1 and not 1 <= self.num_speakers <= self.max_speakers:
            raise ValueError("num_speakers must be -1 or between 1 and max_speakers")
        allowed_voiceprint_models = {
            "campplus",
            "eres2net_base",
            "wespeaker_en_r34_lm",
        }
        allowed_diarization_models = {"campplus", "eres2net_base"}
        if self.voiceprint_model not in allowed_voiceprint_models:
            raise ValueError(
                "voiceprint_model 必须是 campplus、eres2net_base 或 wespeaker_en_r34_lm"
            )
        if self.diarization_embedding not in allowed_diarization_models:
            raise ValueError("diarization_embedding 必须是 campplus 或 eres2net_base")
        if self.speaker_count_mode not in SPEAKER_COUNT_MODES:
            raise ValueError(
                "speaker_count_mode 必须是 adaptive 或 threshold"
            )
        if not 0.0 <= self.min_cluster_weight_ratio < 0.5:
            raise ValueError(
                "min_cluster_weight_ratio must be between 0 and 0.5"
            )
        if not 0.0 <= self.min_solo_evidence_seconds <= 10.0:
            raise ValueError(
                "min_solo_evidence_seconds must be between 0 and 10"
            )
        for name in (
            "cluster_threshold",
            "min_speaker_eigengap",
            "duplicate_similarity",
            "duplicate_waveform_similarity",
            "event_threshold",
            "semantic_speech_threshold",
            "extraction_consistency_threshold",
            "extraction_consistency_margin",
            "music_first_speaker_similarity",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.min_speaker_track_seconds <= 0 or self.min_event_track_seconds <= 0:
            raise ValueError("Minimum track durations must be positive")
        if self.event_window_seconds <= 0 or self.event_hop_seconds <= 0:
            raise ValueError("Event window and hop must be positive")
        if self.reference_seconds < 3.0:
            raise ValueError("reference_seconds must be at least 3 seconds for VoxLock")
        if not 0.0 <= self.diarization_boundary_padding_seconds <= 1.0:
            raise ValueError(
                "diarization_boundary_padding_seconds must be between 0 and 1"
            )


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
    confidence: float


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


def _normalized_with_gain(samples: np.ndarray) -> tuple[np.ndarray, float]:
    centered = remove_dc(samples)
    if len(centered) == 0:
        return centered.astype(np.float32), 1.0
    rms = float(np.sqrt(np.mean(np.square(centered, dtype=np.float64))))
    peak = float(np.max(np.abs(centered)))
    if rms <= 1e-9 or peak <= 1e-9:
        return np.zeros_like(centered, dtype=np.float32), 1.0
    target_rms = 10.0 ** (-20.0 / 20.0)
    peak_ceiling = 10.0 ** (-1.0 / 20.0)
    gain = min(target_rms / rms, peak_ceiling / peak)
    scaled = np.ascontiguousarray(np.clip(centered * gain, -1.0, 1.0), dtype=np.float32)
    return scaled, float(gain)


def _relative_rms(samples: np.ndarray, reference: np.ndarray) -> float:
    left = remove_dc(samples).astype(np.float64)
    right = remove_dc(reference).astype(np.float64)
    denominator = float(np.sqrt(np.mean(right * right))) if len(right) else 0.0
    if denominator <= 1e-12:
        return 0.0
    numerator = float(np.sqrt(np.mean(left * left))) if len(left) else 0.0
    return numerator / denominator


def _fit_music_stems(
    mixture: np.ndarray,
    vocals: np.ndarray,
    accompaniment: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Fit Spleeter stems back to the mixture without changing their masks."""
    if len(mixture) == 0 or not (
        len(mixture) == len(vocals) == len(accompaniment)
    ):
        return None
    matrix = np.stack(
        (
            remove_dc(vocals).astype(np.float64),
            remove_dc(accompaniment).astype(np.float64),
        ),
        axis=1,
    )
    target = remove_dc(mixture).astype(np.float64)
    coefficients, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    if coefficients.shape != (2,) or not np.all(np.isfinite(coefficients)):
        return None
    if np.any((np.abs(coefficients) < 0.10) | (np.abs(coefficients) > 10.0)):
        return None
    fitted_vocals = (vocals * float(coefficients[0])).astype(np.float32)
    fitted_accompaniment = (accompaniment * float(coefficients[1])).astype(
        np.float32
    )
    reconstructed = fitted_vocals.astype(np.float64) + fitted_accompaniment
    error = float(
        np.linalg.norm(target - reconstructed)
        / max(1e-12, float(np.linalg.norm(target)))
    )
    if not np.isfinite(error):
        return None
    return fitted_vocals, fitted_accompaniment, error


def _detect_vocal_activity(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    relative_threshold_db: float = _MUSIC_FIRST_VOCAL_RELATIVE_DB,
    merge_gap_seconds: float = _MUSIC_FIRST_ACTIVITY_GAP_SECONDS,
    min_raw_duration_seconds: float = _MUSIC_FIRST_RAW_ACTIVITY_SECONDS,
    min_duration_seconds: float = _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
) -> list[tuple[float, float]]:
    """Find coarse vocal runs before semantic speech/singing classification."""
    if len(vocals) == 0 or len(vocals) != len(accompaniment):
        return []
    window = max(1, round(_MUSIC_FIRST_VOCAL_WINDOW_SECONDS * sample_rate))
    hop = max(1, round(_MUSIC_FIRST_VOCAL_HOP_SECONDS * sample_rate))
    if len(vocals) < window:
        return []
    vocal64 = vocals.astype(np.float64)
    accompaniment64 = accompaniment.astype(np.float64)
    vocal_energy = np.concatenate(([0.0], np.cumsum(vocal64 * vocal64)))
    accompaniment_energy = np.concatenate(
        ([0.0], np.cumsum(accompaniment64 * accompaniment64))
    )
    active: list[tuple[int, int]] = []
    run_start: int | None = None
    for offset in range(0, len(vocals) - window + 1, hop):
        vocal_rms = float(
            np.sqrt(
                max(0.0, vocal_energy[offset + window] - vocal_energy[offset])
                / window
            )
        )
        accompaniment_rms = float(
            np.sqrt(
                max(
                    0.0,
                    accompaniment_energy[offset + window]
                    - accompaniment_energy[offset],
                )
                / window
            )
        )
        vocal_db = 20.0 * np.log10(vocal_rms) if vocal_rms > 1e-12 else -120.0
        accompaniment_db = (
            20.0 * np.log10(accompaniment_rms)
            if accompaniment_rms > 1e-12
            else -120.0
        )
        is_active = bool(
            vocal_db >= _MUSIC_FIRST_VOCAL_MIN_DBFS
            and vocal_db - accompaniment_db >= relative_threshold_db
        )
        if is_active and run_start is None:
            run_start = offset
        elif not is_active and run_start is not None:
            active.append((run_start, offset + window))
            run_start = None
    if run_start is not None:
        active.append((run_start, len(vocals)))

    merged: list[list[int]] = []
    max_gap = round(merge_gap_seconds * sample_rate)
    min_raw_duration = round(min_raw_duration_seconds * sample_rate)
    min_duration = round(min_duration_seconds * sample_rate)
    for start, end in active:
        if end - start < min_raw_duration:
            continue
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [
        (start / sample_rate, end / sample_rate)
        for start, end in merged
        if end - start >= min_duration
    ]


def _add_isolated_quiet_speech_activity(
    activity: Sequence[tuple[float, float]],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    frames: Sequence[SoundscapeFrame],
    sample_rate: int,
) -> list[tuple[float, float]]:
    """Recover short, quiet speech islands without bridging known turns.

    The main activity detector deliberately favors precision around loud
    music. A short reply can satisfy the same relative level threshold while
    falling below the duration minima; recover only isolated islands whose
    semantic speech evidence is strong so low-level breaths, music artifacts,
    and the gap between two existing turns cannot fuse speakers together.
    """
    primary = list(activity)
    relaxed = _detect_vocal_activity(
        vocals,
        accompaniment,
        sample_rate,
        merge_gap_seconds=0.0,
        min_raw_duration_seconds=_MUSIC_FIRST_ISOLATED_RAW_ACTIVITY_SECONDS,
        min_duration_seconds=_MUSIC_FIRST_ISOLATED_MIN_ACTIVITY_SECONDS,
    )
    additions: list[tuple[float, float]] = []
    for start, end in relaxed:
        if any(
            start < existing_end + _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            and end > existing_start - _MUSIC_FIRST_ISOLATED_GUARD_SECONDS
            for existing_start, existing_end in primary
        ):
            continue
        speech_probability, _music_probability, _singing_probability = (
            _weighted_frame_scores(frames, start, end)
        )
        if speech_probability < _MUSIC_FIRST_ISOLATED_SPEECH_THRESHOLD:
            continue
        additions.append((start, end))
    return sorted([*primary, *additions])


def _weighted_frame_scores(
    frames: Sequence[SoundscapeFrame], start: float, end: float
) -> tuple[float, float, float]:
    speech = music = singing = total = 0.0
    for frame in frames:
        overlap = min(end, frame.end) - max(start, frame.start)
        if overlap <= 0.0:
            continue
        scores = dict(frame.scores)
        speech += frame.speech_probability * overlap
        music += scores.get("music", 0.0) * overlap
        singing += scores.get("singing", 0.0) * overlap
        total += overlap
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    return speech / total, music / total, singing / total


def _classify_vocal_regions(
    intervals: Sequence[tuple[float, float]],
    frames: Sequence[SoundscapeFrame],
    *,
    speech_threshold: float,
    event_threshold: float,
) -> list[_ClassifiedVocalRegion]:
    classified: list[_ClassifiedVocalRegion] = []
    for start, end in intervals:
        speech, music, singing = _weighted_frame_scores(frames, start, end)
        if speech >= speech_threshold:
            kind = "speech"
            confidence = speech
        elif singing >= event_threshold or music >= event_threshold:
            kind = "vocal_music"
            confidence = max(music, singing)
        else:
            kind = "other"
            confidence = max(0.0, 1.0 - max(speech, music, singing))
        classified.append(
            _ClassifiedVocalRegion(
                start=start,
                end=end,
                kind=kind,
                confidence=float(np.clip(confidence, 0.0, 1.0)),
                speech_probability=speech,
                music_probability=music,
                singing_probability=singing,
            )
        )
    return classified


def _merge_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
) -> list[_ClassifiedVocalRegion]:
    merged: list[_ClassifiedVocalRegion] = []
    for region in sorted(regions, key=lambda item: item.start):
        if (
            merged
            and merged[-1].kind == region.kind
            and region.start - merged[-1].end
            <= (
                _MUSIC_FIRST_SPEECH_MERGE_GAP_SECONDS
                if region.kind == "speech"
                else _MUSIC_FIRST_MUSIC_MERGE_GAP_SECONDS
                if region.kind == "vocal_music"
                else _MUSIC_FIRST_ACTIVITY_GAP_SECONDS
            )
        ):
            previous = merged[-1]
            total = max(1e-9, previous.duration + region.duration)
            merged[-1] = _ClassifiedVocalRegion(
                start=previous.start,
                end=max(previous.end, region.end),
                kind=region.kind,
                confidence=(
                    previous.confidence * previous.duration
                    + region.confidence * region.duration
                )
                / total,
                speech_probability=(
                    previous.speech_probability * previous.duration
                    + region.speech_probability * region.duration
                )
                / total,
                music_probability=(
                    previous.music_probability * previous.duration
                    + region.music_probability * region.duration
                )
                / total,
                singing_probability=(
                    previous.singing_probability * previous.duration
                    + region.singing_probability * region.duration
                )
                / total,
            )
        else:
            merged.append(region)
    return merged


def _pad_classified_vocal_regions(
    regions: Sequence[_ClassifiedVocalRegion],
    *,
    padding: float,
    duration: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """Pad each region without allowing opposite classes to overlap."""
    ordered = sorted(regions, key=lambda item: item.start)
    bounds = [
        [max(0.0, item.start - padding), min(duration, item.end + padding)]
        for item in ordered
    ]
    for index in range(len(ordered) - 1):
        left, right = ordered[index], ordered[index + 1]
        if bounds[index][1] <= bounds[index + 1][0]:
            continue
        if left.end <= right.start:
            split = (left.end + right.start) / 2.0
            bounds[index][1] = min(bounds[index][1], split)
            bounds[index + 1][0] = max(bounds[index + 1][0], split)
    return [
        (region, start, end)
        for region, (start, end) in zip(ordered, bounds, strict=True)
        if end > start
    ]


def _similarity_speaker_groups(
    embeddings: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    similarity_threshold: float,
    max_speakers: int,
    target_speakers: int,
) -> list[list[int]]:
    """Average-linkage groups with an explicit similarity floor.

    The target count only caps a naturally over-split partition. It never
    fabricates another speaker when fewer distinct turns are present.
    """
    if not embeddings or len(embeddings) != len(weights):
        return []
    normalized = [l2_normalize(item) for item in embeddings]
    members = [[index] for index in range(len(normalized))]
    centroids = [item.astype(np.float64) for item in normalized]
    totals = [max(1e-6, float(item)) for item in weights]
    while len(members) > 1:
        best_pair: tuple[int, int] | None = None
        best_similarity = -2.0
        for left in range(len(members)):
            for right in range(left + 1, len(members)):
                similarity = float(np.dot(centroids[left], centroids[right]))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_pair = (left, right)
        must_merge = (
            best_similarity >= similarity_threshold
            or len(members) > max_speakers
            or (target_speakers > 0 and len(members) > target_speakers)
        )
        if best_pair is None or not must_merge:
            break
        left, right = best_pair
        combined = centroids[left] * totals[left] + centroids[right] * totals[right]
        totals[left] += totals[right]
        centroids[left] = combined / max(1e-12, np.linalg.norm(combined))
        members[left].extend(members[right])
        del members[right]
        del centroids[right]
        del totals[right]
    return sorted(
        (sorted(group) for group in members),
        key=lambda group: group[0],
    )


def _has_speaker_overlap(
    segments: Sequence[DiarizationSegment], minimum_overlap: float
) -> bool:
    ordered = sorted(segments, key=lambda item: item.start)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if right.start >= left.end:
                break
            if left.speaker == right.speaker:
                continue
            if min(left.end, right.end) - max(left.start, right.start) >= minimum_overlap:
                return True
    return False


def _fade_regions(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
    *,
    fade_ms: float,
) -> np.ndarray:
    result = np.zeros(len(samples), dtype=np.float32)
    fade_samples = max(0, round(fade_ms * sample_rate / 1000.0))
    for start, end in merge_intervals(intervals):
        first = max(0, min(len(samples), round(start * sample_rate)))
        last = max(first, min(len(samples), round(end * sample_rate)))
        if last <= first:
            continue
        chunk = np.array(samples[first:last], dtype=np.float32, copy=True)
        fade = min(fade_samples, len(chunk) // 2)
        if fade > 0:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))).astype(
                np.float32
            )
            chunk[:fade] *= ramp
            chunk[-fade:] *= ramp[::-1]
        result[first:last] = chunk
    return result


def _active_rms_dbfs(
    samples: np.ndarray,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
) -> float | None:
    """Measure only the samples retained by a sparse set of clips."""
    active_energy = 0.0
    active_samples = 0
    for start, end in merge_intervals(intervals):
        first = max(0, min(len(samples), round(start * sample_rate)))
        last = max(first, min(len(samples), round(end * sample_rate)))
        if last <= first:
            continue
        chunk = np.asarray(samples[first:last], dtype=np.float64)
        active_energy += float(np.sum(chunk * chunk))
        active_samples += last - first
    if active_samples == 0 or active_energy <= 0.0:
        return None
    rms = float(np.sqrt(active_energy / active_samples))
    return float(20.0 * np.log10(rms)) if rms > 0.0 else None


def _signal_residual_ratio(source: np.ndarray, extracted: np.ndarray) -> float:
    """Return the unextracted fraction relative to an expected speech signal."""
    expected = np.asarray(source, dtype=np.float64)
    actual = np.asarray(extracted, dtype=np.float64)
    if expected.shape != actual.shape:
        return 1.0
    denominator = float(np.linalg.norm(expected))
    if denominator <= 1e-12:
        return 0.0
    return float(np.linalg.norm(expected - actual) / denominator)


def _mask_music_first_turn(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    sample_rate: int,
    *,
    active_start: float,
    active_end: float,
    start: float,
    end: float,
    fade_ms: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mask one speech turn after removing its projection on accompaniment.

    Spleeter occasionally leaves a small amount of the music bed in its vocal
    stem.  Projecting that component out changes the turn RMS by well under a
    tenth of a decibel on ordinary speech, while removing correlated music
    from the rendered speech track.  The compensation is bounded and skipped
    when accompaniment itself is negligible or implausibly dominant.
    """
    first = max(0, min(len(vocals), round(start * sample_rate)))
    last = max(first, min(len(vocals), round(end * sample_rate)))
    if last <= first:
        empty = np.zeros(len(vocals), dtype=np.float32)
        return empty, np.zeros(0, dtype=np.float32), 0.0
    active_first = max(first, min(last, round(active_start * sample_rate)))
    active_last = max(active_first, min(last, round(active_end * sample_rate)))
    alpha = 0.0
    if active_last > active_first:
        active_vocals = vocals[active_first:active_last].astype(np.float64)
        active_music = accompaniment[active_first:active_last].astype(np.float64)
        denominator = float(np.dot(active_music, active_music))
        music_level = rms_dbfs(accompaniment[active_first:active_last])
        if denominator > 1e-12 and music_level is not None and music_level >= -55.0:
            candidate_alpha = float(np.dot(active_vocals, active_music) / denominator)
            if np.isfinite(candidate_alpha) and abs(candidate_alpha) <= 0.25:
                alpha = candidate_alpha
    cleaned = np.zeros_like(vocals, dtype=np.float32)
    if alpha == 0.0:
        cleaned[first:last] = vocals[first:last]
    else:
        cleaned[first:last] = (
            vocals[first:last].astype(np.float64)
            - alpha * accompaniment[first:last].astype(np.float64)
        ).astype(np.float32)
    masked = _fade_regions(cleaned, sample_rate, [(start, end)], fade_ms=fade_ms)
    return masked, masked[first:last], alpha


def _clean_music_first_segment(
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    first: int,
    last: int,
) -> np.ndarray:
    """Project one short segment away from locally correlated accompaniment."""
    vocal_slice = np.asarray(vocals[first:last], dtype=np.float64)
    music_slice = np.asarray(accompaniment[first:last], dtype=np.float64)
    denominator = float(np.dot(music_slice, music_slice))
    if denominator <= 1e-12 or len(vocal_slice) == 0:
        return vocal_slice.astype(np.float32)
    alpha = float(np.dot(vocal_slice, music_slice) / denominator)
    alpha = float(np.clip(alpha, -0.25, 0.25))
    return (vocal_slice - alpha * music_slice).astype(np.float32)


def _split_music_first_speech_regions(
    regions: Sequence[
        tuple[_ClassifiedVocalRegion, float, float]
    ],
    vocals: np.ndarray,
    accompaniment: np.ndarray,
    embedder: CamPlusEmbedder,
    engine_config: EngineConfig,
    sample_rate: int,
    *,
    similarity_threshold: float,
) -> list[tuple[_ClassifiedVocalRegion, float, float]]:
    """Recover speaker changes bridged by residual music in a long speech run.

    Energy valleys propose candidate boundaries. A boundary is accepted only
    when embeddings measured before and after it are below the speaker
    similarity threshold, so ordinary pauses within one speaker are retained.
    """
    result: list[tuple[_ClassifiedVocalRegion, float, float]] = []
    window_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_WINDOW_SECONDS * sample_rate),
    )
    hop_samples = max(
        1,
        round(_MUSIC_FIRST_SPLIT_VALLEY_HOP_SECONDS * sample_rate),
    )
    for region, start, end in regions:
        duration = end - start
        if duration < max(
            _MUSIC_FIRST_SPLIT_MIN_REGION_SECONDS,
            _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS * 2.0,
        ):
            result.append((region, start, end))
            continue
        region_first = max(0, min(len(vocals), round(start * sample_rate)))
        region_last = max(
            region_first,
            min(len(vocals), round(end * sample_rate)),
        )
        if region_last - region_first < window_samples:
            result.append((region, start, end))
            continue
        centers: list[float] = []
        levels: list[float] = []
        for offset in range(
            region_first,
            region_last - window_samples + 1,
            hop_samples,
        ):
            cleaned = _clean_music_first_segment(
                vocals,
                accompaniment,
                offset,
                offset + window_samples,
            )
            mean_square = float(np.mean(cleaned.astype(np.float64) ** 2))
            levels.append(10.0 * np.log10(max(mean_square, 1e-24)))
            centers.append((offset + window_samples / 2.0) / sample_rate)
        if len(levels) < 3:
            result.append((region, start, end))
            continue
        level_array = np.asarray(levels, dtype=np.float64)
        minimum_distance = max(
            1,
            round(
                _MUSIC_FIRST_SPLIT_MIN_VALLEY_SEPARATION_SECONDS / (
                    hop_samples / sample_rate
                )
            ),
        )
        peak_indices, _ = find_peaks(
            -level_array,
            distance=minimum_distance,
            prominence=_MUSIC_FIRST_SPLIT_MIN_PROMINENCE_DB,
        )
        candidates = sorted(
            (
                (float(level_array[index]), float(centers[index]))
                for index in peak_indices
                if centers[index] - start >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                and end - centers[index] >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
            ),
            key=lambda item: item[0],
        )[:_MUSIC_FIRST_SPLIT_MAX_CANDIDATES]
        accepted: list[tuple[float, float]] = []
        for _, center in candidates:
            left_end = max(
                start,
                center - _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            left_start = max(
                start,
                left_end - _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            right_start = min(
                end,
                center + _MUSIC_FIRST_SPLIT_EDGE_GUARD_SECONDS,
            )
            right_end = min(
                end,
                right_start + _MUSIC_FIRST_SPLIT_CONTEXT_SECONDS,
            )
            if left_end <= left_start or right_end <= right_start:
                continue
            left_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(left_start * sample_rate),
                round(left_end * sample_rate),
            )
            right_audio = _clean_music_first_segment(
                vocals,
                accompaniment,
                round(right_start * sample_rate),
                round(right_end * sample_rate),
            )
            try:
                left_windows = extract_windows(
                    embedder,
                    left_audio,
                    engine_config,
                )
                right_windows = extract_windows(
                    embedder,
                    right_audio,
                    engine_config,
                )
                if not left_windows or not right_windows:
                    continue
                left_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in left_windows],
                        [item.weight for item in left_windows],
                    )
                )
                right_embedding = l2_normalize(
                    weighted_aggregate(
                        [item.embedding for item in right_windows],
                        [item.weight for item in right_windows],
                    )
                )
                similarity = float(np.dot(left_embedding, right_embedding))
            except (BvrError, OSError, RuntimeError, ValueError):
                continue
            if similarity < similarity_threshold:
                accepted.append((similarity, center))
        boundaries: list[float] = [start]
        for _, center in sorted(accepted):
            if all(
                abs(center - existing) >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS
                for existing in boundaries
            ) and end - center >= _MUSIC_FIRST_SPLIT_MIN_TURN_SECONDS:
                boundaries.append(center)
        boundaries.append(end)
        boundaries.sort()
        for left, right in pairwise(boundaries):
            result.append(
                (
                    replace(region, start=left, end=right),
                    left,
                    right,
                )
            )
    return result


def _resample_to_master(
    samples: np.ndarray, source_rate: int, master: MasterAudio
) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if source_rate != master.sample_rate and len(audio):
        divisor = gcd(int(source_rate), int(master.sample_rate))
        audio = resample_poly(
            audio,
            int(master.sample_rate) // divisor,
            int(source_rate) // divisor,
        ).astype(np.float32)
    if len(audio) < master.frame_count:
        audio = np.pad(audio, (0, master.frame_count - len(audio)))
    return np.ascontiguousarray(audio[: master.frame_count], dtype=np.float32)


def _candidate_mask(
    samples: np.ndarray,
    sr: int,
    clips: Sequence[tuple[float, float, float]],
    fade_ms: float,
) -> np.ndarray:
    return _fade_regions(
        samples, sr, [(start, end) for start, end, _ in clips], fade_ms=fade_ms
    )


class Decomposer:
    """Convert one mixed audio input into an aligned, labeled multitrack project."""

    sample_rate = 16000

    def __init__(
        self,
        config: DecompositionConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
    ):
        self.config = config or DecompositionConfig()
        cfg = self.config
        self._models_dir = Path(models_dir).expanduser() if models_dir else None
        use_blind_separation = (
            cfg.enable_blind_speaker_separation
            and find_spec("torch") is not None
            and find_spec("speechbrain") is not None
        )
        self.models: ModelPaths = ensure_models(
            self._models_dir,
            include_denoiser=False,
            include_semantic=cfg.enable_event_tracks,
            include_diarization=cfg.enable_diarization,
            include_target_extraction=cfg.enable_target_extraction,
            include_blind_separation=use_blind_separation,
            include_music_separation=cfg.enable_music_separation,
            include_eres2net=(
                cfg.voiceprint_model == "eres2net_base"
                or (
                    cfg.enable_diarization
                    and cfg.diarization_embedding == "eres2net_base"
                )
            ),
            include_wespeaker_en=(cfg.voiceprint_model == "wespeaker_en_r34_lm"),
            download=cfg.auto_download,
        )
        self._engine_config = EngineConfig(
            num_threads=cfg.num_threads,
            provider=cfg.provider,
            auto_download=False,
            enable_denoiser=False,
            enable_semantic_filter=cfg.enable_event_tracks,
            embedding_model=cfg.voiceprint_model,
            use_full_context_embedding=cfg.use_full_context_embedding,
        )
        embedder_path, self._speaker_model_id, self._speaker_model_sha256 = (
            self.models.speaker_model(cfg.voiceprint_model)
        )
        self._embedder = CamPlusEmbedder(
            embedder_path,
            self._engine_config,
            model_id=self._speaker_model_id,
        )
        self._segmenter = SileroSegmenter(self.models.silero_vad, self._engine_config)
        self._semantic = (
            SemanticAssessor(
                self.models.audio_tagger_model,
                self.models.audio_tagger_labels,
                self._engine_config,
            )
            if cfg.enable_event_tracks
            and self.models.audio_tagger_model is not None
            and self.models.audio_tagger_labels is not None
            else None
        )
        self._diarizer = (
            SherpaDiarizer(
                self.models.pyannote_segmentation,
                self.models.speaker_model(cfg.diarization_embedding)[0],
                num_speakers=cfg.num_speakers,
                cluster_threshold=cfg.cluster_threshold,
                speaker_count_mode=cfg.speaker_count_mode,
                min_speaker_eigengap=cfg.min_speaker_eigengap,
                min_cluster_weight_ratio=cfg.min_cluster_weight_ratio,
                min_solo_evidence_seconds=cfg.min_solo_evidence_seconds,
                max_speakers=cfg.max_speakers,
                min_duration_on=cfg.min_duration_on,
                min_duration_off=cfg.min_duration_off,
                boundary_padding_seconds=cfg.diarization_boundary_padding_seconds,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_diarization and self.models.pyannote_segmentation is not None
            else None
        )
        self._extractor = (
            TargetSpeakerExtractor(
                self.models.voxlock_enroll,
                self.models.voxlock_chunk,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_target_extraction
            and self.models.voxlock_enroll is not None
            and self.models.voxlock_chunk is not None
            else None
        )
        self._blind_separator: SepFormerSeparator | None = None
        self._blind_separation_warning = ""
        if cfg.enable_blind_speaker_separation:
            separator_dir = self.models.sepformer_libri3mix
            if separator_dir is None:
                self._blind_separation_warning = (
                    "blind_speaker_separation_unavailable:"
                    "install bvr[sepformer]"
                )
            else:
                try:
                    self._blind_separator = SepFormerSeparator(separator_dir)
                except (
                    ImportError,
                    ModelError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as exc:
                    self._blind_separation_warning = (
                        f"blind_speaker_separation_unavailable:{exc}"
                    )
        self._music = (
            SpleeterSeparator(
                self.models.spleeter_vocals,
                self.models.spleeter_accompaniment,
                num_threads=cfg.num_threads,
                provider=cfg.provider,
            )
            if cfg.enable_music_separation
            and self.models.spleeter_vocals is not None
            and self.models.spleeter_accompaniment is not None
            else None
        )
        self._music_first_state: _MusicFirstState | None = None
        self._gallery: Gallery | None = None
        self._gallery_warning = ""
        if gallery_path is not None:
            path = Path(gallery_path).expanduser()
            if path.is_file():
                try:
                    self._gallery = Gallery(
                        path,
                        model_id=self._embedding_recipe_id,
                        model_sha256=self._speaker_model_sha256,
                        embedding_dim=self._embedder.dim,
                    )
                except (GalleryError, ModelMismatchError, ValueError) as exc:
                    self._gallery_warning = f"声纹库不可用：{exc}"
            else:
                self._gallery_warning = f"声纹库不存在，未给轨道映射姓名：{path}"

    @property
    def _embedding_recipe_id(self) -> str:
        return f"{self._speaker_model_id}{self._engine_config.embedding_recipe_suffix}"

    def _speech_probability(self, audio: np.ndarray) -> float:
        if self._semantic is None:
            return 1.0
        return self._semantic.assess(audio, self.sample_rate).speech_probability

    def _embed_track(
        self, audio: np.ndarray, intervals: Sequence[tuple[float, float]]
    ) -> np.ndarray:
        embeddings = []
        weights = []
        normalized = normalize_level(
            audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        merged = merge_intervals(intervals)
        covered_samples = sum(
            max(
                0,
                min(len(audio), round(end * self.sample_rate))
                - max(0, round(start * self.sample_rate)),
            )
            for start, end in merged
        )
        speech_ratio = covered_samples / len(audio) if len(audio) else 0.0
        if (
            self._engine_config.use_full_context_embedding
            and len(audio)
            <= round(self._engine_config.full_context_max_seconds * self.sample_rate)
            and speech_ratio >= self._engine_config.min_full_context_speech_ratio
        ):
            return self._embedder.embed(normalized, self.sample_rate)
        for start, end in merged:
            first = max(0, min(len(audio), round(start * self.sample_rate)))
            last = max(first, min(len(audio), round(end * self.sample_rate)))
            if last <= first:
                continue
            windows = extract_windows(
                self._embedder, normalized[first:last], self._engine_config
            )
            for window in windows:
                embeddings.append(window.embedding)
                weights.append(window.weight)
        if not embeddings:
            raise BvrError("无法从人声片段提取声纹")
        return weighted_aggregate(embeddings, weights)

    def _analyze_candidate(
        self, audio: np.ndarray, origin: str
    ) -> _SpeechCandidate | None:
        if len(audio) == 0:
            return None
        normalized = normalize_level(
            audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        segments = self._segmenter.segments(normalized, self.sample_rate)
        intervals = [
            (
                segment.start_sample / self.sample_rate,
                segment.end_sample / self.sample_rate,
            )
            for segment in segments
        ]
        merged = merge_intervals(intervals, max_gap_seconds=0.10)
        total_duration = sum(end - start for start, end in merged)
        if total_duration < self.config.min_speaker_track_seconds:
            return None
        excerpts = []
        remaining = int(5.0 * self.sample_rate)
        for start, end in merged:
            first = round(start * self.sample_rate)
            last = round(end * self.sample_rate)
            take = min(remaining, last - first)
            if take > 0:
                excerpts.append(normalized[first : first + take])
                remaining -= take
            if remaining <= 0:
                break
        speech_probability = self._speech_probability(np.concatenate(excerpts))
        if speech_probability < self.config.semantic_speech_threshold:
            return None
        masked = _fade_regions(
            audio, self.sample_rate, merged, fade_ms=self.config.fade_ms
        )
        active = []
        for start, end in merged:
            first = round(start * self.sample_rate)
            last = round(end * self.sample_rate)
            active.append(masked[first:last])
        active_audio = np.concatenate(active) if active else masked
        level = rms_dbfs(active_audio)
        if level is None or level < self.config.min_track_rms_dbfs:
            return None
        embedding = self._embed_track(masked, merged)
        clips = tuple((start, end, float(speech_probability)) for start, end in merged)
        return _SpeechCandidate(
            audio=masked,
            clips=clips,
            embedding=embedding,
            confidence=float(speech_probability),
            origins=(origin,),
        )

    def _merge_candidates(
        self, first: _SpeechCandidate, second: _SpeechCandidate
    ) -> _SpeechCandidate:
        block = int(0.05 * self.sample_rate)
        merged = np.zeros(max(len(first.audio), len(second.audio)), dtype=np.float32)
        for start in range(0, len(merged), block):
            end = min(len(merged), start + block)
            left = (
                first.audio[start:end]
                if start < len(first.audio)
                else np.zeros(0, dtype=np.float32)
            )
            right = (
                second.audio[start:end]
                if start < len(second.audio)
                else np.zeros(0, dtype=np.float32)
            )
            left_energy = float(np.sum(np.square(left, dtype=np.float64)))
            right_energy = float(np.sum(np.square(right, dtype=np.float64)))
            chosen = right if right_energy > left_energy else left
            merged[start : start + len(chosen)] = chosen
        intervals = [(start, end) for start, end, _ in (*first.clips, *second.clips)]
        intervals = merge_intervals(intervals, max_gap_seconds=0.10)
        confidence = max(first.confidence, second.confidence)
        embeddings = [first.embedding, second.embedding]
        weights = [max(first.duration, 0.01), max(second.duration, 0.01)]
        identity_scores = [
            value
            for value in (first.identity_score, second.identity_score)
            if value is not None
        ]
        return _SpeechCandidate(
            audio=merged,
            clips=tuple((start, end, confidence) for start, end in intervals),
            embedding=weighted_aggregate(embeddings, weights),
            confidence=confidence,
            origins=tuple(dict.fromkeys((*first.origins, *second.origins))),
            speaker_id=first.speaker_id or second.speaker_id,
            display_name=first.display_name or second.display_name,
            identity_score=max(identity_scores) if identity_scores else None,
            identity_ambiguous=(
                first.identity_ambiguous or second.identity_ambiguous
            ),
        cluster_id=first.cluster_id if first.cluster_id is not None else second.cluster_id,
        cluster_similarity=max(
            [
                value
                for value in (first.cluster_similarity, second.cluster_similarity)
                if value is not None
            ],
            default=None,
        ),
        competitor_similarity=max(
            [
                value
                for value in (
                    first.competitor_similarity,
                    second.competitor_similarity,
                )
                if value is not None
            ],
            default=None,
        ),
        crosstalk_gated_seconds=(
            first.crosstalk_gated_seconds + second.crosstalk_gated_seconds
        ),
        )

    def _duplicate_index(
        self, candidate: _SpeechCandidate, existing: list[_SpeechCandidate]
    ) -> int | None:
        best_index = None
        best_score = self.config.duplicate_similarity
        for index, item in enumerate(existing):
            candidate_is_diarization = any(
                origin.startswith("diarization:")
                for origin in candidate.origins
            )
            item_is_diarization = any(
                origin.startswith("diarization:") for origin in item.origins
            )
            if (
                candidate_is_diarization
                and item_is_diarization
                and candidate.cluster_id is not None
                and item.cluster_id is not None
                and candidate.cluster_id != item.cluster_id
            ):
                score = float(
                    np.dot(
                        l2_normalize(candidate.embedding),
                        l2_normalize(item.embedding),
                    )
                )
                if score >= best_score:
                    best_score = score
                    best_index = index
                continue
            left = candidate.audio[: min(len(candidate.audio), len(item.audio))]
            right = item.audio[: len(left)]
            wave_norm = float(np.linalg.norm(left) * np.linalg.norm(right))
            if wave_norm > 1e-9:
                waveform_score = float(np.dot(left, right) / wave_norm)
                if waveform_score >= self.config.duplicate_waveform_similarity:
                    return index
            score = float(
                np.dot(l2_normalize(candidate.embedding), l2_normalize(item.embedding))
            )
            if score >= best_score:
                best_score = score
                best_index = index
        return best_index

    def _build_reference(
        self,
        mixture: np.ndarray,
        segments: Sequence[DiarizationSegment],
    ) -> np.ndarray | None:
        chunks = []
        remaining = int(self.config.reference_seconds * self.sample_rate)
        for segment in sorted(segments, key=lambda item: item.duration, reverse=True):
            first = max(0, round(segment.start * self.sample_rate))
            last = min(len(mixture), round(segment.end * self.sample_rate))
            take = min(remaining, last - first)
            if take <= 0:
                continue
            chunks.append(mixture[first : first + take])
            remaining -= take
            if remaining <= 0:
                break
        if not chunks:
            return None
        reference = np.concatenate(chunks).astype(np.float32)
        minimum = int(3.0 * self.sample_rate)
        if len(reference) < minimum:
            reference = np.tile(reference, int(np.ceil(minimum / len(reference))))[
                :minimum
            ]
        return np.ascontiguousarray(reference, dtype=np.float32)

    @staticmethod
    def _solo_segments(
        segments: Sequence[DiarizationSegment], speaker: int
    ) -> list[DiarizationSegment]:
        blockers = [
            (segment.start, segment.end)
            for segment in segments
            if segment.speaker != speaker
        ]
        solo: list[DiarizationSegment] = []
        for segment in segments:
            if segment.speaker != speaker:
                continue
            pieces = [(segment.start, segment.end)]
            for block_start, block_end in blockers:
                next_pieces: list[tuple[float, float]] = []
                for start, end in pieces:
                    if block_end <= start or block_start >= end:
                        next_pieces.append((start, end))
                        continue
                    if block_start > start:
                        next_pieces.append((start, block_start))
                    if block_end < end:
                        next_pieces.append((block_end, end))
                pieces = next_pieces
            solo.extend(
                DiarizationSegment(start, end, speaker)
                for start, end in pieces
                if end - start >= 0.25
            )
        return solo

    def _diarization_prototypes(
        self, mixture: np.ndarray, diarization: DiarizationResult
    ) -> dict[int, np.ndarray]:
        by_speaker = diarization.by_speaker()
        segments = diarization.segments
        prototypes: dict[int, np.ndarray] = {}
        for speaker, rows in sorted(
            by_speaker.items(),
            key=lambda item: min(segment.start for segment in item[1]),
        ):
            solo = self._solo_segments(segments, speaker)
            if sum(item.duration for item in solo) < 0.5:
                continue
            reference = self._build_reference(mixture, solo)
            if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                continue
            normalized = normalize_level(
                reference,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            try:
                prototypes[int(speaker)] = self._embedder.embed(
                    normalized, self.sample_rate
                )
            except (BvrError, ValueError):
                continue
        return prototypes

    @staticmethod
    def _extraction_diarization(
        diarization: DiarizationResult | None,
    ) -> DiarizationResult | None:
        if diarization is None or not diarization.reliable_segments:
            return diarization
        # Reassigned short slots improve the diarization timeline, but must not
        # rewrite the higher-quality anchors used to extract tracks.
        return DiarizationResult(
            segments=diarization.reliable_segments,
            num_speakers=diarization.num_speakers,
            cluster_centroids=diarization.cluster_centroids,
            clustering=diarization.clustering,
            reliable_segments=diarization.reliable_segments,
            raw_segments=diarization.raw_segments,
        )

    @staticmethod
    def _match_prototypes(
        embedding: np.ndarray, prototypes: dict[int, np.ndarray]
    ) -> tuple[int, PrototypeMatch, int | None] | None:
        if not prototypes:
            return None
        cluster_ids = sorted(prototypes)
        match = match_to_prototypes(
            embedding, [prototypes[cluster_id] for cluster_id in cluster_ids]
        )
        if match is None:
            return None
        cluster_id = cluster_ids[match.index]
        competitor_id = (
            cluster_ids[match.competitor_index]
            if match.competitor_index is not None
            else None
        )
        return cluster_id, match, competitor_id

    def _match_passes_consistency(self, similarity: float, margin: float | None) -> bool:
        if not self.config.enforce_extraction_consistency:
            return True
        if similarity < self.config.extraction_consistency_threshold:
            return False
        return not (
            margin is not None
            and margin < self.config.extraction_consistency_margin
        )

    def _whole_track_matches(self, similarity: float) -> bool:
        if not self.config.enforce_extraction_consistency:
            return True
        return similarity >= self.config.extraction_consistency_threshold

    def _target_match(
        self,
        embedding: np.ndarray,
        target: np.ndarray,
        rivals: Sequence[np.ndarray],
    ) -> tuple[float, float | None, float | None]:
        vector = l2_normalize(embedding)
        similarity = float(np.dot(vector, l2_normalize(target)))
        if not rivals:
            return similarity, None, None
        normalized_rivals = [l2_normalize(item) for item in rivals]
        rival_similarity = max(
            float(np.dot(vector, rival)) for rival in normalized_rivals
        )
        return similarity, rival_similarity, similarity - rival_similarity

    def _gate_candidate_regions(
        self,
        candidate: _SpeechCandidate,
        target: np.ndarray,
        rivals: Sequence[np.ndarray],
    ) -> _SpeechCandidate | None:
        cfg = self.config
        if (
            not cfg.enforce_extraction_consistency
            or not cfg.enable_crosstalk_gating
            or not candidate.clips
        ):
            return candidate
        normalized_target = l2_normalize(target)
        normalized_rivals = [l2_normalize(item) for item in rivals]
        gating_config = replace(
            self._engine_config,
            embedding_hop_seconds=self._engine_config.embedding_window_seconds,
        )
        accepted: list[tuple[float, float, float]] = []
        for start, end, speech_confidence in candidate.clips:
            first = max(0, min(len(candidate.audio), round(start * self.sample_rate)))
            last = max(first, min(len(candidate.audio), round(end * self.sample_rate)))
            if last <= first:
                continue
            try:
                windows = extract_windows(
                    self._embedder,
                    candidate.audio[first:last],
                    gating_config,
                )
            except (BvrError, ValueError):
                continue
            for window in windows:
                similarity = float(
                    np.dot(window.embedding, normalized_target)
                )
                competitor = (
                    max(
                        float(np.dot(window.embedding, rival))
                        for rival in normalized_rivals
                    )
                    if normalized_rivals
                    else None
                )
                margin = (
                    similarity - competitor if competitor is not None else None
                )
                if not self._match_passes_consistency(similarity, margin):
                    continue
                window_start = max(
                    start, (first + window.start_sample) / self.sample_rate
                )
                window_end = min(
                    end, (first + window.end_sample) / self.sample_rate
                )
                if window_end > window_start:
                    accepted.append(
                        (window_start, window_end, float(speech_confidence))
                    )
        if not accepted:
            return None
        intervals = merge_intervals(
            [(start, end) for start, end, _ in accepted],
            max_gap_seconds=0.05,
        )
        total_duration = sum(end - start for start, end in intervals)
        if total_duration < cfg.min_speaker_track_seconds:
            return None
        gated_audio = _fade_regions(
            candidate.audio,
            self.sample_rate,
            intervals,
            fade_ms=cfg.fade_ms,
        )
        chunks = []
        for start, end in intervals:
            first = max(0, round(start * self.sample_rate))
            last = min(len(gated_audio), round(end * self.sample_rate))
            if last > first:
                chunks.append(gated_audio[first:last])
        if not chunks:
            return None
        active_audio = np.concatenate(chunks)
        level = rms_dbfs(active_audio)
        if level is None or level < cfg.min_track_rms_dbfs:
            return None
        combined = normalize_level(
            active_audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        try:
            embedding = self._embedder.embed(combined, self.sample_rate)
        except (BvrError, ValueError):
            return None
        confidence = sum(
            speech_conf * (end - start) for start, end, speech_conf in accepted
        ) / max(1e-9, sum(end - start for start, end, _ in accepted))
        return _SpeechCandidate(
            audio=np.ascontiguousarray(gated_audio, dtype=np.float32),
            clips=tuple((start, end, confidence) for start, end in intervals),
            embedding=embedding,
            confidence=float(confidence),
            origins=candidate.origins,
            speaker_id=candidate.speaker_id,
            display_name=candidate.display_name,
            identity_score=candidate.identity_score,
            identity_ambiguous=candidate.identity_ambiguous,
            cluster_id=candidate.cluster_id,
            cluster_similarity=candidate.cluster_similarity,
            competitor_similarity=candidate.competitor_similarity,
            crosstalk_gated_seconds=max(
                0.0, candidate.duration - total_duration
            ),
        )

    def _align_blind_candidate(
        self,
        candidate: _SpeechCandidate,
        prototypes: dict[int, np.ndarray],
    ) -> tuple[_SpeechCandidate, int | None, bool | None]:
        """Match and gate a blind candidate against anonymous prototypes.

        Returns the possibly gated candidate, its matched cluster, and whether
        a confident match was gated successfully (``None`` means no confident
        cluster match, ``False`` means gating fell back conservatively).
        """
        if not prototypes:
            return candidate, None, None
        matched = self._match_prototypes(candidate.embedding, prototypes)
        if matched is None:
            return candidate, None, None
        cluster_id, match, _ = matched
        candidate.cluster_id = cluster_id
        candidate.cluster_similarity = match.similarity
        candidate.competitor_similarity = match.competitor_similarity
        if not self._whole_track_matches(match.similarity):
            candidate.cluster_id = None
            candidate.cluster_similarity = None
            candidate.competitor_similarity = None
            return candidate, None, None
        rivals = [
            vector
            for item_id, vector in prototypes.items()
            if item_id != cluster_id
        ]
        gated = self._gate_candidate_regions(
            candidate, prototypes[cluster_id], rivals
        )
        minimum_kept = max(
            self.config.min_speaker_track_seconds,
            0.55 * candidate.duration,
        )
        if gated is not None and gated.duration >= minimum_kept:
            return gated, cluster_id, True
        return candidate, cluster_id, False

    def _analyze_separated_stem(
        self,
        audio: np.ndarray,
        origin: str,
    ) -> _SpeechCandidate | None:
        """Analyze an already separated continuous stem without masking it.

        Applying VAD/region gating to a blind-separation output removes its
        reverberation tails and short low-confidence intervals. SepFormer
        stems therefore stay continuous; VAD is used only for a speech-presence
        sanity check, and source association does not trim regions.
        """
        array = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if len(array) == 0:
            return None
        level = rms_dbfs(array)
        if level is None or level < self.config.min_track_rms_dbfs:
            return None
        normalized = normalize_level(
            array,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        speech_probability = self._speech_probability(normalized)
        if speech_probability < self.config.semantic_speech_threshold:
            return None
        try:
            embedding = self._embedder.embed(normalized, self.sample_rate)
        except (BvrError, ValueError):
            return None
        duration = len(array) / self.sample_rate
        return _SpeechCandidate(
            audio=array,
            clips=((0.0, duration, float(speech_probability)),),
            embedding=embedding,
            confidence=float(speech_probability),
            origins=(origin,),
        )

    def _associate_blind_candidate(
        self,
        candidate: _SpeechCandidate,
        prototypes: dict[int, np.ndarray],
    ) -> int | None:
        """Attach prototype similarity without applying crosstalk region gating."""
        if not prototypes:
            return None
        matched = self._match_prototypes(candidate.embedding, prototypes)
        if matched is None:
            return None
        cluster_id, match, _ = matched
        if not self._whole_track_matches(match.similarity):
            return None
        candidate.cluster_id = cluster_id
        candidate.cluster_similarity = match.similarity
        candidate.competitor_similarity = match.competitor_similarity
        return cluster_id

    def _separate_initial_speakers_continuous(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """Blind-separate up to three streams before residual discovery.

        SepFormer-Libri3Mix is not a speaker counter: it always returns three
        streams, including silent or redundant masks for mixtures with fewer
        speakers. Active streams are therefore identified by their correlation
        with the mixture, capped or extended using independent diarization
        evidence, and only the selected streams are fitted back into mixture
        amplitude before residual recovery continues with VoxLock.
        """
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        raw_stems = self._blind_separator.separate(mixture)
        mixture64 = remove_dc(mixture).astype(np.float64)
        mixture_norm = float(np.linalg.norm(mixture64))
        if mixture_norm <= 1e-12:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        correlations: list[float] = []
        rms_values: list[float] = []
        consistencies: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
            normalized_stem = normalize_level(
                stem,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            windows = extract_windows(
                self._embedder,
                normalized_stem,
                self._engine_config,
            )
            consistencies.append(
                mean_pairwise_cosine([window.embedding for window in windows])
                if windows
                else 0.0
            )
        max_rms = max(rms_values, default=0.0)
        max_correlation = max(correlations, default=0.0)
        correlation_balance = (
            min(correlations) / max_correlation
            if max_correlation > 1e-12
            else 1.0
        )
        sorted_rms = sorted(rms_values)
        median_rms = sorted_rms[len(sorted_rms) // 2] if sorted_rms else 0.0
        active_indices = [
            index
            for index, (correlation, rms, consistency) in enumerate(
                zip(correlations, rms_values, consistencies)
            )
            if rms >= 0.07 * max_rms
            and (correlation >= 0.50 or consistency >= 0.55)
            and not (
                correlation_balance < 0.60
                and rms >= max(1.5 * median_rms, 0.5 * max_rms)
                and consistency < 0.50
                and sum(
                    other_rms >= 0.08 * max_rms
                    for other_index, other_rms in enumerate(rms_values)
                    if other_index != index
                )
                >= 2
            )
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        analyzed_by_index: dict[int, _SpeechCandidate] = {}
        for index in active_indices:
            candidate = self._analyze_separated_stem(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
                analyzed_by_index[index] = candidate
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        active_count = len(analyzed)
        explicit = self.config.num_speakers > 0
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        else:
            # Active-stem filtering is deliberately independent from the
            # diarization count. Reverb and babble destabilize the slot
            # clustering before separation, while SepFormer still exposes
            # coherent active streams. Diarization is used for identity
            # association, not to erase already separated speakers.
            desired = active_count
        desired = max(1, min(desired, active_count))

        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )[:desired]
        selected_indices = [item[0] for item in ranked]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for index, coefficient in zip(selected_indices, coefficients):
            base_candidate = analyzed_by_index[index]
            candidate = replace(
                base_candidate,
                audio=(base_candidate.audio * float(coefficient)).astype(np.float32),
            )
            matched_cluster = self._associate_blind_candidate(candidate, prototypes)
            if matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            # Keep the continuous stem as the final output, but use the
            # VAD/prototype-gated view for residual accounting. This preserves
            # reverberation tails in the rendered track while still leaving
            # inter-speaker leakage available to later VoxLock passes on clean
            # 4+ speaker mixtures.
            removal_audio = candidate.audio
            removal_view = self._analyze_candidate(candidate.audio, origin)
            if removal_view is not None:
                removal_view, removal_cluster, gate_state = (
                    self._align_blind_candidate(removal_view, prototypes)
                )
                removal_audio = removal_view.audio
                if gate_state is True and removal_cluster is not None:
                    covered_clusters.add(removal_cluster)
                elif gate_state is False:
                    crosstalk_fallbacks += 1
            residual = residual - removal_audio
            if candidate.cluster_id is None:
                candidate.cluster_id = next_cluster_id
                prototypes[next_cluster_id] = candidate.embedding
                next_cluster_id += 1
            # Once the frontend has selected distinct active streams, keep
            # them as separate hypotheses. Waveform/embedding duplicate
            # heuristics are for iterative VoxLock outputs; applying them here
            # merges reverberant speakers whose embeddings move close.
            candidates.append(candidate)
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            False,
        )

    def _separate_initial_speakers(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        if self.config.continuous_sepformer_stems:
            return self._separate_initial_speakers_continuous(
                mixture,
                prototypes,
                diarization_cluster_ids,
                estimated_target,
                next_cluster_id,
            )
        return self._separate_initial_speakers_gated(
            mixture,
            prototypes,
            diarization_cluster_ids,
            estimated_target,
            next_cluster_id,
        )

    @staticmethod
    def _lagged_waveform_correlation(
        first: np.ndarray,
        second: np.ndarray,
        sample_rate: int,
        *,
        min_lag_seconds: float = 0.025,
        max_lag_seconds: float = 0.60,
    ) -> float:
        """Return peak normalized correlation at a nonzero echo-like delay."""
        length = min(len(first), len(second))
        if length <= 1 or sample_rate <= 0:
            return 0.0
        left = remove_dc(first[:length]).astype(np.float64)
        right = remove_dc(second[:length]).astype(np.float64)
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-12:
            return 0.0
        min_lag = max(1, round(min_lag_seconds * sample_rate))
        max_lag = min(
            length - 1, round(max_lag_seconds * sample_rate)
        )
        if min_lag > max_lag:
            return 0.0
        values = correlate(left, right, mode="full", method="fft")
        center = len(right) - 1
        negative = values[
            max(0, center - max_lag) : max(0, center - min_lag + 1)
        ]
        positive = values[
            min(len(values), center + min_lag) : min(
                len(values), center + max_lag + 1
            )
        ]
        peaks = [
            float(np.max(np.abs(side)))
            for side in (negative, positive)
            if len(side)
        ]
        return max(peaks, default=0.0) / denominator

    @classmethod
    def _group_echo_speaker_stems(
        cls,
        ranked: Sequence[tuple[int, float, _SpeechCandidate]],
        raw_stems: Sequence[np.ndarray],
        sample_rate: int,
    ) -> list[list[tuple[int, float, _SpeechCandidate]]]:
        """Unite active stems that contain delayed copies of one voice.

        Distinct overlapping speakers can have similar voiceprints or
        zero-lag correlation under heavy overlap. A consistent nonzero-lag
        waveform peak, together with a close voiceprint, instead indicates
        that two masks are direct and reflected versions of one voice.
        """
        parent = list(range(len(ranked)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        vectors = [l2_normalize(item[2].embedding) for item in ranked]
        for left in range(len(ranked)):
            for right in range(left + 1, len(ranked)):
                similarity = float(np.dot(vectors[left], vectors[right]))
                if similarity < 0.75:
                    continue
                lagged = cls._lagged_waveform_correlation(
                    raw_stems[ranked[left][0]],
                    raw_stems[ranked[right][0]],
                    sample_rate,
                )
                if lagged >= 0.20:
                    union(left, right)

        grouped: dict[int, list[tuple[int, float, _SpeechCandidate]]] = {}
        for position, item in enumerate(ranked):
            grouped.setdefault(find(position), []).append(item)
        return list(grouped.values())

    def _separate_initial_speakers_gated(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """Blind-separate up to three streams before residual discovery.

        SepFormer-Libri3Mix is not a speaker counter: it always returns three
        streams, including silent or redundant masks for mixtures with fewer
        speakers. Active streams are therefore identified by their correlation
        with the mixture, capped or extended using independent diarization
        evidence, and only the selected streams are fitted back into mixture
        amplitude before residual recovery continues with VoxLock.
        """
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        raw_stems = self._blind_separator.separate(mixture)
        mixture64 = remove_dc(mixture).astype(np.float64)
        mixture_norm = float(np.linalg.norm(mixture64))
        if mixture_norm <= 1e-12:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        correlations: list[float] = []
        rms_values: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
        max_rms = max(rms_values, default=0.0)
        active_indices = [
            index
            for index, (correlation, rms) in enumerate(
                zip(correlations, rms_values)
            )
            if correlation >= 0.50 and rms >= 0.20 * max_rms
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        for index in active_indices:
            candidate = self._analyze_candidate(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        normalized = [l2_normalize(item[2].embedding) for item in analyzed]
        max_pair_similarity = 0.0
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                max_pair_similarity = max(
                    max_pair_similarity,
                    float(np.dot(normalized[left], normalized[right])),
                )

        active_count = len(analyzed)
        explicit = self.config.num_speakers > 0
        base_count = (
            self.config.num_speakers if explicit else estimated_target
        )
        analyzed_correlations = [item[1] for item in analyzed]
        correlation_balance = (
            min(analyzed_correlations) / max(analyzed_correlations)
            if analyzed_correlations and max(analyzed_correlations) > 1e-12
            else 1.0
        )
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        elif base_count >= 3:
            desired = min(3, active_count)
        elif active_count == 3:
            if (
                base_count <= 1
                and correlation_balance >= 0.75
                and max_pair_similarity < 0.80
            ):
                desired = 3
            elif base_count <= 1:
                desired = 1
            elif correlation_balance >= 0.75 or max_pair_similarity < 0.80:
                desired = 3
            else:
                desired = min(2, base_count)
        elif base_count <= 1:
            desired = 1
        else:
            desired = min(max(base_count, 1), active_count)
        desired = max(1, min(desired, active_count))

        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )
        if explicit:
            groups = [[item] for item in ranked]
        else:
            groups = self._group_echo_speaker_stems(
                ranked, raw_stems, self.sample_rate
            )
        echo_collapse = len(groups) < len(ranked)
        selected_groups = groups[:desired]
        selected_items = [item for group in selected_groups for item in group]
        selected_indices = [item[0] for item in selected_items]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )
        coefficient_by_index = {
            index: float(coefficient)
            for index, coefficient in zip(selected_indices, coefficients)
        }

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for group in selected_groups:
            if len(group) == 1:
                index = group[0][0]
                scaled = (
                    raw_stems[index] * coefficient_by_index[index]
                ).astype(np.float32)
            else:
                combined = np.zeros(len(mixture), dtype=np.float64)
                for index, _, _ in group:
                    combined += (
                        raw_stems[index].astype(np.float64)
                        * coefficient_by_index[index]
                    )
                scaled = combined.astype(np.float32)
            candidate = self._analyze_candidate(scaled, origin)
            if candidate is None:
                continue
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, prototypes
            )
            if gated_ok is True and matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            elif gated_ok is False:
                crosstalk_fallbacks += 1
            residual = residual - candidate.audio
            next_cluster_id = self._store_blind_candidate(
                candidate,
                candidates,
                prototypes,
                diarization_cluster_ids,
                next_cluster_id,
            )
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            echo_collapse,
        )

    def _recover_speakers_with_sepformer(
        self,
        residual: np.ndarray,
        candidates: list[_SpeechCandidate],
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
    ]:
        """Run a second SepFormer pass when the first three stems saturated."""
        separator = getattr(self, "_blind_separator", None)
        if separator is None or len(residual) == 0:
            return residual, candidates, next_cluster_id, set(), 0
        residual64 = remove_dc(residual).astype(np.float64)
        residual_norm = float(np.linalg.norm(residual64))
        if residual_norm <= 1e-12:
            return residual, candidates, next_cluster_id, set(), 0
        raw_stems = separator.separate(residual)
        correlations: list[float] = []
        rms_values: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, residual64)))
                / max(1e-12, float(np.linalg.norm(centered)) * residual_norm)
            )
        max_rms = max(rms_values, default=0.0)
        origin = "sepformer:residual_pass"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        analyzed_by_index: dict[int, _SpeechCandidate] = {}
        for index, (correlation, rms) in enumerate(zip(correlations, rms_values)):
            if correlation < 0.50 or rms < 0.15 * max_rms:
                continue
            candidate = self._analyze_separated_stem(raw_stems[index], origin)
            if candidate is None:
                continue
            if not self._is_novel_residual_candidate(
                candidate.embedding,
                candidates,
                similarity_threshold=0.65,
            ):
                continue
            analyzed.append((index, correlation, candidate))
            analyzed_by_index[index] = candidate
        if not analyzed:
            return residual, candidates, next_cluster_id, set(), 0

        selected = analyzed[: max(0, self.config.max_speakers - len(candidates))]
        if not selected:
            return residual, candidates, next_cluster_id, set(), 0
        matrix = np.stack([raw_stems[item[0]] for item in selected], axis=1).astype(
            np.float64
        )
        coefficients, *_ = np.linalg.lstsq(
            matrix, residual.astype(np.float64), rcond=None
        )
        updated_residual = residual.copy()
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for (index, _, _), coefficient in zip(selected, coefficients):
            base_candidate = analyzed_by_index[index]
            candidate = replace(
                base_candidate,
                audio=(base_candidate.audio * float(coefficient)).astype(np.float32),
            )
            candidate, matched_cluster, gate_state = self._align_blind_candidate(
                candidate, prototypes
            )
            if gate_state is True and matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            elif gate_state is False:
                crosstalk_fallbacks += 1
            updated_residual = updated_residual - candidate.audio
            next_cluster_id = self._store_blind_candidate(
                candidate,
                candidates,
                prototypes,
                diarization_cluster_ids,
                next_cluster_id,
            )
        return (
            updated_residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
        )

    def _separate_speakers_in_windows(
        self,
        mixture: np.ndarray,
        *,
        window_seconds: float = _WINDOWED_SEPARATION_WINDOW_SECONDS,
        hop_seconds: float = _WINDOWED_SEPARATION_HOP_SECONDS,
    ) -> tuple[list[_SpeechCandidate], float]:
        """Separate long recordings window by window and stitch global tracks."""
        if (
            self._blind_separator is None
            or window_seconds <= 0.0
            or hop_seconds <= 0.0
        ):
            return [], 0.0
        sample_rate = self.sample_rate
        window_samples = round(window_seconds * sample_rate)
        hop_samples = round(hop_seconds * sample_rate)
        total_samples = len(mixture)
        if total_samples <= window_samples:
            return [], 0.0

        starts: list[int] = []
        for raw_start in range(0, total_samples, hop_samples):
            start = (
                raw_start
                if raw_start + window_samples <= total_samples
                else max(0, total_samples - window_samples)
            )
            minimum_tail_advance = round(
                _WINDOWED_MIN_TAIL_ADVANCE_SECONDS * sample_rate
            )
            if (
                window_seconds == _WINDOWED_SEPARATION_WINDOW_SECONDS
                and start == total_samples - window_samples
                and len(starts) >= 4
                and start - starts[-1] < minimum_tail_advance
            ):
                # A shifted final window that starts very close to the previous
                # window mostly repeats the same audio. Keep the aligned tail
                # window, but replace its redundant predecessor so near-identical
                # local stems do not become extra global speakers. Require four
                # earlier windows so short recordings keep every bridging view.
                starts[-1] = start
            elif start not in starts:
                starts.append(start)
        if len(starts) < 2:
            return [], 0.0

        origin = "sepformer:windowed_3mix"
        rows: list[_WindowedSpeakerStem] = []
        for chunk_id, start in enumerate(starts):
            end = min(total_samples, start + window_samples)
            segment = mixture[start:end]
            raw_stems = self._blind_separator.separate(segment)
            mixture64 = remove_dc(segment).astype(np.float64)
            mixture_norm = float(np.linalg.norm(mixture64))
            if mixture_norm <= 1e-12:
                continue
            rms_values: list[float] = []
            signed_correlations: list[float] = []
            for stem in raw_stems:
                centered = remove_dc(stem).astype(np.float64)
                rms_values.append(
                    float(np.sqrt(np.mean(centered * centered)))
                )
                signed_correlations.append(
                    float(np.dot(centered, mixture64))
                    / max(
                        1e-12,
                        float(np.linalg.norm(centered)) * mixture_norm,
                    )
                )
            max_rms = max(rms_values, default=0.0)
            for stem, signed_correlation, rms in zip(
                raw_stems, signed_correlations, rms_values
            ):
                correlation = abs(signed_correlation)
                if (
                    correlation < _WINDOWED_MIN_STEM_CORRELATION
                    or rms < _WINDOWED_MIN_STEM_RMS_RATIO * max_rms
                ):
                    continue
                array = np.asarray(stem, dtype=np.float32).reshape(-1)
                if len(array) < len(segment):
                    array = np.pad(array, (0, len(segment) - len(array)))
                array = np.ascontiguousarray(array[: len(segment)])
                # SepFormer output channels can carry either waveform sign.
                # Align every local stem to the mixture before embedding and
                # stitching; otherwise non-overlapping windows of the same
                # speaker can cancel when the final least-squares gain is
                # computed.
                if signed_correlation < 0.0:
                    array = -array
                candidate = self._analyze_separated_stem(array, origin)
                if candidate is None:
                    continue
                rows.append(
                    _WindowedSpeakerStem(
                        start_sample=start,
                        end_sample=end,
                        chunk_id=chunk_id,
                        audio=array,
                        embedding=candidate.embedding,
                        score=correlation * rms,
                        confidence=candidate.confidence,
                    )
                )

        if len(rows) < 2:
            return [], 0.0
        clustered = cluster_constrained_speaker_embeddings(
            np.stack([row.embedding for row in rows]),
            groups=[row.chunk_id for row in rows],
            weights=np.asarray(
                [row.end_sample - row.start_sample for row in rows],
                dtype=np.float64,
            ),
            max_speakers=self.config.max_speakers,
        )
        cluster_scores = {
            label: sum(
                row.score
                for row, assigned in zip(rows, clustered.labels)
                if assigned == label
            )
            for label in range(clustered.num_speakers)
        }
        kept_labels = [
            label
            for label, score in cluster_scores.items()
            if score >= _WINDOWED_MIN_CLUSTER_SCORE
        ]
        if not kept_labels:
            return [], float(clustered.silhouette)

        mixture64 = remove_dc(mixture).astype(np.float64)
        candidates: list[_SpeechCandidate] = []
        for label in kept_labels:
            group = sorted(
                (
                    row
                    for row, assigned in zip(rows, clustered.labels)
                    if assigned == label
                ),
                key=lambda row: row.start_sample,
            )
            max_score = max(max(row.score, 1e-4) for row in group)
            stitched = np.zeros(total_samples, dtype=np.float64)
            weight_sum = np.zeros(total_samples, dtype=np.float64)
            for row in group:
                audio = row.audio.astype(np.float64).copy()
                span = slice(row.start_sample, row.end_sample)
                existing_weight = weight_sum[span]
                mask = existing_weight > 0.0
                if int(np.count_nonzero(mask)) > round(0.5 * sample_rate):
                    existing = np.zeros_like(audio)
                    existing[mask] = (
                        stitched[span][mask] / existing_weight[mask]
                    )
                    left = remove_dc(audio[mask])
                    right = remove_dc(existing[mask])
                    if float(np.dot(left, right)) < 0.0:
                        audio = -audio
                relative = max(row.score, 1e-4) / max_score
                taper = tukey(len(audio), 0.15)
                weight = taper * (relative**_WINDOWED_WEIGHT_POWER)
                stitched[span] += audio * weight
                weight_sum[span] += weight
            track = np.divide(
                stitched,
                weight_sum,
                out=np.zeros_like(stitched),
                where=weight_sum > 1e-9,
            )
            energy = float(np.dot(track, track))
            if energy <= 1e-12:
                continue
            coefficient = float(np.dot(track, mixture64) / energy)
            if abs(coefficient) <= 1e-8:
                continue
            scaled = (track * coefficient).astype(np.float32)
            intervals = merge_intervals(
                (
                    row.start_sample / sample_rate,
                    row.end_sample / sample_rate,
                )
                for row in group
            )
            confidence = float(
                np.clip(np.mean([row.confidence for row in group]), 0.0, 1.0)
            )
            candidates.append(
                _SpeechCandidate(
                    audio=scaled,
                    clips=tuple(
                        (start, end, confidence)
                        for start, end in intervals
                    ),
                    embedding=l2_normalize(clustered.centroids[label]),
                    confidence=confidence,
                    origins=(origin,),
                    cluster_id=len(candidates),
                )
            )
        return candidates, float(clustered.silhouette)

    @staticmethod
    def _should_use_windowed_separation(
        *,
        full_count: int,
        windowed_count: int,
        diarization_count: int,
        residual_ratio: float,
        windowed_silhouette: float,
    ) -> bool:
        if full_count <= 2 and diarization_count <= 2:
            return False
        if residual_ratio <= 0.12:
            return False
        if windowed_count > full_count:
            return (
                windowed_silhouette
                >= _WINDOWED_MIN_REPLACEMENT_SILHOUETTE
            )
        return windowed_silhouette >= 0.65

    @staticmethod
    def _select_windowed_result(
        results: Sequence[tuple[list[_SpeechCandidate], float]],
        *,
        max_speakers: int,
    ) -> tuple[list[_SpeechCandidate], float]:
        if not results:
            return [], 0.0
        denominator = max(1, max_speakers)

        def rank(
            item: tuple[list[_SpeechCandidate], float],
        ) -> tuple[float, float, int]:
            count = len(item[0])
            silhouette = item[1]
            recall_evidence = min(
                1.0,
                max(
                    0.0,
                    silhouette / _WINDOWED_MIN_REPLACEMENT_SILHOUETTE,
                ),
            )
            return (
                silhouette
                + _WINDOWED_RECALL_WEIGHT
                * count
                / denominator
                * recall_evidence,
                silhouette,
                count,
            )

        return max(results, key=rank)

    @staticmethod
    def _should_retry_short_windows(
        candidate_count: int,
        silhouette: float,
        max_speakers: int,
    ) -> bool:
        return (
            silhouette < 0.5
            and candidate_count < min(max_speakers, 7)
        )

    @staticmethod
    def _should_try_dense_overlap_window(
        candidate_counts: Sequence[int],
    ) -> bool:
        return bool(candidate_counts) and max(candidate_counts) <= (
            _WINDOWED_DENSE_MAX_CANDIDATES
        )

    def _store_blind_candidate(
        self,
        candidate: _SpeechCandidate,
        candidates: list[_SpeechCandidate],
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        next_cluster_id: int,
    ) -> int:
        """Merge or append a peeled candidate and update anonymous prototypes."""
        duplicate = self._duplicate_index(candidate, candidates)
        if duplicate is None:
            if candidate.cluster_id is None:
                candidate.cluster_id = next_cluster_id
                prototypes[next_cluster_id] = candidate.embedding
                next_cluster_id += 1
            candidates.append(candidate)
            return next_cluster_id
        existing = candidates[duplicate]
        if candidate.cluster_id is None:
            candidate.cluster_id = existing.cluster_id
        merged = self._merge_candidates(existing, candidate)
        if (
            existing.cluster_id is not None
            and existing.cluster_id not in diarization_cluster_ids
            and existing.cluster_id in prototypes
        ):
            prototypes[existing.cluster_id] = merged.embedding
        candidates[duplicate] = merged
        return next_cluster_id

    def _residual_anchor_score(
        self,
        normalized_residual: np.ndarray,
        segment: SpeechSegment,
    ) -> float:
        start_sample = segment.start_sample
        end_sample = segment.end_sample
        excerpt = normalized_residual[start_sample:end_sample]
        duration = (end_sample - start_sample) / self.sample_rate
        return float(
            np.sqrt(np.mean(np.square(excerpt, dtype=np.float64)))
            * min(3.0, duration)
        )

    @staticmethod
    def _is_novel_residual_candidate(
        embedding: np.ndarray,
        seed_candidates: Sequence[_SpeechCandidate],
        *,
        similarity_threshold: float = 0.55,
    ) -> bool:
        vector = l2_normalize(embedding)
        for candidate in seed_candidates:
            similarity = float(np.dot(vector, l2_normalize(candidate.embedding)))
            if similarity >= similarity_threshold:
                return False
        return True

    def _assign_known_identities(self, candidates: list[_SpeechCandidate]) -> None:
        if self._gallery is None:
            return
        for candidate in candidates:
            rows = self._gallery.search(candidate.embedding, top_k=2)
            if not rows:
                continue
            top = rows[0]
            threshold = (
                top["threshold"]
                if top["threshold"] is not None
                else self._engine_config.match_threshold
            )
            if top["score"] < threshold:
                continue
            if len(rows) >= 2:
                margin = float(top["score"] - rows[1]["score"])
                if margin < self._engine_config.match_margin:
                    candidate.identity_ambiguous = True
                    continue
            candidate.speaker_id = top["speaker_id"]
            candidate.display_name = top["display_name"]
            candidate.identity_score = float(top["score"])

    def _deduplicate_known(
        self, candidates: list[_SpeechCandidate]
    ) -> list[_SpeechCandidate]:
        result: list[_SpeechCandidate] = []
        known_index: dict[str, int] = {}
        for candidate in candidates:
            if candidate.speaker_id and candidate.speaker_id in known_index:
                index = known_index[candidate.speaker_id]
                result[index] = self._merge_candidates(result[index], candidate)
            else:
                if candidate.speaker_id:
                    known_index[candidate.speaker_id] = len(result)
                result.append(candidate)
        return result

    def _select_final_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        estimated_target: int,
    ) -> list[_SpeechCandidate]:
        ranked = sorted(
            candidates,
            key=lambda item: (item.duration, item.confidence),
            reverse=True,
        )
        if not ranked:
            return []
        if self.config.num_speakers > 0:
            return ranked[: self.config.num_speakers]
        limit = min(len(ranked), self.config.max_speakers)
        expected = min(max(estimated_target, 1), limit)
        selected = list(ranked[:expected])
        strongest = ranked[0]
        minimum_extra = max(
            self.config.min_speaker_track_seconds,
            0.30 * strongest.duration,
        )
        selected.extend(
            item
            for item in ranked[expected:limit]
            if item.duration >= minimum_extra
        )
        return selected[:limit]

    def _extract_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        # A Decomposer instance can process several files in one evaluation
        # run, so any pending music-first context must never leak across calls.
        self._music_first_state = None
        music_first = self._extract_music_first_speech_tracks(mixture_scaled)
        if music_first is not None:
            return music_first
        return self._extract_conventional_speech_tracks(mixture_scaled)

    def _extract_music_first_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]] | None:
        """Separate vocals from accompaniment before speech diarization.

        Spleeter is used only when the full mixture contains sustained music
        evidence and the two fitted stems reconstruct that mixture accurately.
        Speech-only recordings therefore stay on the established SepFormer /
        VoxLock route.
        """
        cfg = self.config
        music = getattr(self, "_music", None)
        semantic = getattr(self, "_semantic", None)
        embedder = getattr(self, "_embedder", None)
        if (
            music is None
            or semantic is None
            or embedder is None
            or not cfg.enable_music_separation
            or not cfg.enable_event_tracks
            or len(mixture_scaled) == 0
        ):
            return None
        sample_rate = int(getattr(self, "sample_rate", 16000))
        duration = len(mixture_scaled) / float(sample_rate)
        analyzer = SoundscapeAnalyzer(
            semantic,
            window_seconds=cfg.event_window_seconds,
            hop_seconds=cfg.event_hop_seconds,
            confidence_threshold=cfg.event_threshold,
        )
        mixture_frames = tuple(analyzer.frames(mixture_scaled, sample_rate))
        strong_music_seconds = 0.0
        strong_music_scores: list[float] = []
        for frame in mixture_frames:
            scores = dict(frame.scores)
            evidence = max(scores.get("music", 0.0), scores.get("singing", 0.0))
            if evidence >= 0.50:
                strong_music_seconds += frame.end - frame.start
                strong_music_scores.append(evidence)
        required_music_seconds = max(
            _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_SECONDS,
            duration * _MUSIC_FIRST_MIN_MUSIC_EVIDENCE_RATIO,
        )
        if strong_music_seconds < required_music_seconds:
            return None
        try:
            raw_vocals, raw_accompaniment = music.separate(
                mixture_scaled, sample_rate
            )
        except (ModelError, OSError, RuntimeError, ValueError):
            return None
        fitted = _fit_music_stems(
            mixture_scaled, raw_vocals, raw_accompaniment
        )
        if fitted is None:
            return None
        vocals_scaled, accompaniment_scaled, reconstruction_error = fitted
        if reconstruction_error > _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR:
            return None
        activity = _detect_vocal_activity(
            vocals_scaled, accompaniment_scaled, sample_rate
        )
        activity = _add_isolated_quiet_speech_activity(
            activity,
            vocals_scaled,
            accompaniment_scaled,
            mixture_frames,
            sample_rate,
        )
        if sum(end - start for start, end in activity) < max(
            _MUSIC_FIRST_MIN_ACTIVITY_SECONDS,
            cfg.min_speaker_track_seconds,
        ):
            return None
        classified = _classify_vocal_regions(
            activity,
            mixture_frames,
            speech_threshold=max(0.50, cfg.semantic_speech_threshold),
            event_threshold=max(0.35, cfg.event_threshold),
        )
        merged_regions = _merge_classified_vocal_regions(classified)
        padded_regions = _pad_classified_vocal_regions(
            merged_regions,
            padding=cfg.diarization_boundary_padding_seconds,
            duration=duration,
        )
        # Activity detection already includes conservative frame guards. Do
        # not re-introduce the full silence/music guard as speech clip time;
        # that made short turns start in the accompaniment before the voice.
        speech_regions = [
            (region, region.start, region.end)
            for region in merged_regions
            if region.kind == "speech"
        ]
        if speech_regions:
            speech_regions = _split_music_first_speech_regions(
                speech_regions,
                vocals_scaled,
                accompaniment_scaled,
                embedder,
                self._engine_config,
                sample_rate,
                similarity_threshold=cfg.music_first_speaker_similarity,
            )
        vocal_music_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "vocal_music"
        ]
        unclassified_regions = [
            (region, start, end)
            for region, start, end in padded_regions
            if region.kind == "other"
        ]
        vocal_music_intervals = tuple(
            (start, end) for _, start, end in vocal_music_regions
        )
        vocal_music_audio = _fade_regions(
            vocals_scaled,
            sample_rate,
            vocal_music_intervals,
            fade_ms=cfg.fade_ms,
        )
        music_intervals = tuple(
            merge_intervals(
                [
                    (frame.start, frame.end)
                    for frame in mixture_frames
                    if max(
                        dict(frame.scores).get("music", 0.0),
                        dict(frame.scores).get("singing", 0.0),
                    )
                    >= max(0.35, cfg.event_threshold)
                ],
                max_gap_seconds=max(1.0, cfg.event_hop_seconds * 1.5),
                min_duration_seconds=cfg.min_event_track_seconds,
            )
        )
        if not music_intervals:
            music_intervals = vocal_music_intervals
        vocal_music_confidence = (
            sum(region.confidence * (end - start) for region, start, end in vocal_music_regions)
            / max(
                1e-9,
                sum(end - start for _, start, end in vocal_music_regions),
            )
            if vocal_music_regions
            else 0.0
        )
        unclassified_intervals = tuple(
            (start, end) for _, start, end in unclassified_regions
        )
        warnings: list[str] = []
        unclassified_seconds = sum(
            end - start for start, end in unclassified_intervals
        )
        if unclassified_seconds > 0.0:
            warnings.append(
                f"unclassified_vocal_activity_seconds={unclassified_seconds:.3f}"
            )

        speech_vocal_scaled = _fade_regions(
            vocals_scaled,
            sample_rate,
            [(start, end) for _, start, end in speech_regions],
            fade_ms=cfg.fade_ms,
        )
        route = "turn_grouping"
        candidates: list[_SpeechCandidate] = []
        overlap_residual_ratio: float | None = None
        unresolved_overlap = False
        conservative_embedding_fallbacks = 0
        diarizer = getattr(self, "_diarizer", None)
        overlap_detected = False
        if diarizer is not None and speech_regions:
            try:
                overlap_result = diarizer.process(
                    normalize_level(
                        speech_vocal_scaled,
                        target_rms_dbfs=self._engine_config.target_rms_dbfs,
                        peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
                    ),
                    sample_rate,
                )
                raw_segments = (
                    overlap_result.raw_segments
                    if overlap_result.raw_segments
                    else overlap_result.segments
                )
                overlap_detected = _has_speaker_overlap(
                    raw_segments,
                    _MUSIC_FIRST_MIN_DIARIZATION_OVERLAP_SECONDS,
                )
            except (BvrError, OSError, RuntimeError, ValueError):
                overlap_detected = False
        if overlap_detected:
            conventional = self._extract_conventional_speech_tracks(
                speech_vocal_scaled
            )
            conventional_candidates, _, conventional_warnings = conventional
            if conventional_candidates:
                candidates = [
                    replace(
                        candidate,
                        origins=tuple(
                            dict.fromkeys(
                                (*candidate.origins, "spleeter:music_first_vocals")
                            )
                        ),
                    )
                    for candidate in conventional_candidates
                ]
                warnings.extend(conventional_warnings)
                route = "overlap_separation"
                extracted_speech = np.zeros_like(speech_vocal_scaled)
                for candidate in candidates:
                    extracted_speech += candidate.audio
                overlap_residual_ratio = _signal_residual_ratio(
                    speech_vocal_scaled, extracted_speech
                )
                if (
                    overlap_residual_ratio
                    > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
                ):
                    unresolved_overlap = True
                    warnings.append("possible_unresolved_speech_in_background")
            else:
                unresolved_overlap = True
                warnings.append("possible_unresolved_overlap")

        if not candidates:
            turn_audio: list[np.ndarray] = []
            turn_embeddings: list[np.ndarray] = []
            turn_bounds: list[tuple[float, float, float]] = []
            turn_residualized: list[bool] = []
            for region, start, end in speech_regions:
                audio, clean_slice, projection = _mask_music_first_turn(
                    vocals_scaled,
                    accompaniment_scaled,
                    sample_rate,
                    active_start=region.start,
                    active_end=region.end,
                    start=start,
                    end=end,
                    fade_ms=cfg.fade_ms,
                )
                if clean_slice.size == 0:
                    continue
                first = max(
                    0,
                    min(len(vocals_scaled), round(start * sample_rate)),
                )
                last = max(
                    first,
                    min(len(vocals_scaled), round(end * sample_rate)),
                )
                # Keep both the projected and original views when a turn was
                # residualized. Projection is bounded and may be skipped on a
                # different turn of the same speaker; using both views keeps
                # identity comparison stable while still reducing music bias.
                embedding_sources = [clean_slice]
                if projection != 0.0:
                    embedding_sources.append(vocals_scaled[first:last])
                turn_embedding_parts: list[np.ndarray] = []
                for embedding_source in embedding_sources:
                    try:
                        windows = extract_windows(
                            embedder,
                            embedding_source,
                            self._engine_config,
                        )
                        if windows:
                            turn_embedding_parts.append(
                                weighted_aggregate(
                                    [window.embedding for window in windows],
                                    [window.weight for window in windows],
                                )
                            )
                    except (BvrError, OSError, RuntimeError, ValueError):
                        continue
                embedding = (
                    weighted_aggregate(
                        turn_embedding_parts,
                        [1.0] * len(turn_embedding_parts),
                    )
                    if turn_embedding_parts
                    else np.zeros(0, dtype=np.float32)
                )
                turn_audio.append(audio)
                turn_embeddings.append(embedding)
                turn_bounds.append((start, end, region.confidence))
                turn_residualized.append(projection != 0.0)
            valid_indices = [
                index
                for index, embedding in enumerate(turn_embeddings)
                if embedding.size > 0
            ]
            groups = _similarity_speaker_groups(
                [turn_embeddings[index] for index in valid_indices],
                [turn_bounds[index][1] - turn_bounds[index][0] for index in valid_indices],
                similarity_threshold=cfg.music_first_speaker_similarity,
                max_speakers=cfg.max_speakers,
                target_speakers=max(0, cfg.num_speakers),
            )
            mapped_groups = [
                [valid_indices[index] for index in group] for group in groups
            ]
            valid_set = set(valid_indices)
            unavailable_indices = [
                index for index in range(len(turn_audio)) if index not in valid_set
            ]
            if unavailable_indices:
                conservative_embedding_fallbacks = len(unavailable_indices)
                warnings.append(
                    f"speech_turn_embedding_unavailable:"
                    f"{conservative_embedding_fallbacks}"
                )
                if mapped_groups:
                    largest_group = max(
                        range(len(mapped_groups)),
                        key=lambda group_index: sum(
                            turn_bounds[index][1] - turn_bounds[index][0]
                            for index in mapped_groups[group_index]
                        ),
                    )
                    mapped_groups[largest_group].extend(unavailable_indices)
                    mapped_groups[largest_group].sort()
                else:
                    mapped_groups = [unavailable_indices]
            mapped_groups.sort(key=lambda group: min(group))
            for cluster_id, group in enumerate(mapped_groups):
                group_audio = np.zeros(len(vocals_scaled), dtype=np.float32)
                for index in group:
                    group_audio += turn_audio[index]
                durations = [
                    max(1e-6, turn_bounds[index][1] - turn_bounds[index][0])
                    for index in group
                ]
                usable_embeddings = [
                    turn_embeddings[index]
                    for index in group
                    if turn_embeddings[index].size > 0
                ]
                usable_weights = [
                    duration
                    for index, duration in zip(group, durations, strict=True)
                    if turn_embeddings[index].size > 0
                ]
                group_embedding = (
                    weighted_aggregate(usable_embeddings, usable_weights)
                    if usable_embeddings
                    else np.zeros(0, dtype=np.float32)
                )
                group_confidence = float(
                    sum(
                        turn_bounds[index][2] * duration
                        for index, duration in zip(group, durations, strict=True)
                    )
                    / sum(durations)
                )
                origins = ["spleeter:music_first_vocals"]
                if any(turn_residualized[index] for index in group):
                    origins.append("accompaniment_projection")
                if any(index in unavailable_indices for index in group):
                    origins.append("embedding_unavailable_conservative_group")
                candidates.append(
                    _SpeechCandidate(
                        audio=group_audio,
                        clips=tuple(
                            (
                                turn_bounds[index][0],
                                turn_bounds[index][1],
                                turn_bounds[index][2],
                            )
                            for index in group
                        ),
                        embedding=group_embedding,
                        confidence=group_confidence,
                        origins=tuple(origins),
                        cluster_id=cluster_id,
                    )
                )
            if getattr(self, "_gallery", None) is not None:
                for candidate in candidates:
                    if candidate.embedding.size > 0:
                        self._assign_known_identities([candidate])
                candidates = self._deduplicate_known(candidates)
            candidates.sort(key=lambda item: item.start)

        residual = mixture_scaled.copy()
        for candidate in candidates:
            residual = residual - candidate.audio
        residual = np.ascontiguousarray(residual - vocal_music_audio, dtype=np.float32)
        self._music_first_state = _MusicFirstState(
            vocals_scaled=vocals_scaled,
            accompaniment_scaled=accompaniment_scaled,
            vocal_music_intervals=vocal_music_intervals,
            music_intervals=music_intervals,
            unclassified_intervals=unclassified_intervals,
            mixture_frames=mixture_frames,
            vocal_music_confidence=vocal_music_confidence,
            music_confidence=float(np.mean(strong_music_scores)),
            reconstruction_error=reconstruction_error,
            route=route,
            speech_turns=len(speech_regions),
            background_models=tuple(
                dict.fromkeys(
                    (
                        "spleeter",
                        "audio-tagger",
                        *(
                            ("voxlock",)
                            if any(
                                "voxlock" in origin
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                        *(
                            ("sepformer-libri3mix",)
                            if any(
                                origin.startswith("sepformer:")
                                for candidate in candidates
                                for origin in candidate.origins
                            )
                            else ()
                        ),
                    )
                )
            ),
            overlap_residual_ratio=overlap_residual_ratio,
            unresolved_overlap=unresolved_overlap,
            conservative_embedding_fallbacks=conservative_embedding_fallbacks,
        )
        return candidates, residual, warnings

    def _extract_conventional_speech_tracks(
        self, mixture_scaled: np.ndarray
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        cfg = self.config
        residual = mixture_scaled.copy()
        candidates: list[_SpeechCandidate] = []
        warnings: list[str] = []
        diarization = (
            self._diarizer.process(mixture_scaled, self.sample_rate)
            if self._diarizer is not None
            else None
        )
        diarization = self._extraction_diarization(diarization)
        estimated_target = (
            int(diarization.num_speakers) if diarization is not None else 0
        )
        target_count = min(
            cfg.max_speakers,
            cfg.num_speakers
            if cfg.num_speakers > 0
            else (estimated_target if estimated_target > 0 else cfg.max_speakers),
        )
        long_unknown_two_speaker = (
            diarization is not None
            and self._extractor is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and estimated_target == 2
            and target_count == 2
            and len(mixture_scaled)
            >= round(_LONG_TWO_SPEAKER_DIARIZATION_MIN_SECONDS * self.sample_rate)
        )
        reference_diarization = diarization
        if long_unknown_two_speaker and diarization is not None:
            raw_speakers = {
                segment.speaker for segment in diarization.raw_segments
            }
            if len(raw_speakers) >= target_count:
                reference_diarization = replace(
                    diarization,
                    segments=diarization.raw_segments,
                )
        prototypes = (
            self._diarization_prototypes(
                mixture_scaled, reference_diarization
            )
            if reference_diarization is not None
            else {}
        )
        diarization_cluster_ids = set(prototypes)
        next_cluster_id = max(prototypes, default=-1) + 1
        covered_clusters: set[int] = set()
        mismatch_rejections = 0
        crosstalk_fallbacks = 0
        prefer_diarization_extraction = (
            long_unknown_two_speaker and len(prototypes) >= target_count
        )
        # Diarization supplies the baseline speaker count, but blind peeling is
        # also allowed to surface independent speakers that were missing from
        # the non-overlap diarization evidence.
        pool_limit = cfg.max_speakers + 2

        allow_voxlock_residual = not prefer_diarization_extraction
        frontend_candidates: list[_SpeechCandidate] = []
        blind_separator = getattr(self, "_blind_separator", None)
        if blind_separator is not None and not prefer_diarization_extraction:
            try:
                (
                    residual,
                    candidates,
                    next_cluster_id,
                    covered_clusters,
                    frontend_fallbacks,
                    frontend_echo_collapse,
                ) = self._separate_initial_speakers(
                    mixture_scaled,
                    prototypes,
                    diarization_cluster_ids,
                    estimated_target,
                    next_cluster_id,
                )
                crosstalk_fallbacks += frontend_fallbacks
                frontend_candidates = list(candidates)
                # A fixed three-source frontend that only needed one or two
                # active streams, or whose delayed echo masks collapsed into
                # one voice, has not provided evidence of another speaker.
                allow_voxlock_residual = (
                    not frontend_echo_collapse
                    and (
                        len(candidates) >= blind_separator.num_sources
                        or target_count > len(candidates)
                    )
                )
            except (BvrError, RuntimeError, ValueError, OSError) as exc:
                warnings.append(f"blind_speaker_separation_failed:{exc}")

        if (
            blind_separator is not None
            and allow_voxlock_residual
            and candidates
            and not cfg.continuous_sepformer_stems
            and (
                len(candidates) < blind_separator.num_sources
                or max(estimated_target, cfg.num_speakers) > 3
            )
        ):
            try:
                candidates_before_recovery = len(candidates)
                (
                    residual,
                    candidates,
                    next_cluster_id,
                    recovered_clusters,
                    recovered_fallbacks,
                ) = self._recover_speakers_with_sepformer(
                    residual,
                    candidates,
                    prototypes,
                    diarization_cluster_ids,
                    next_cluster_id,
                )
                covered_clusters.update(recovered_clusters)
                crosstalk_fallbacks += recovered_fallbacks
                frontend_candidates = list(candidates)
                if (
                    len(candidates) > candidates_before_recovery
                    and len(candidates) >= 4
                ):
                    residual_rms = float(
                        np.sqrt(np.mean(np.square(residual, dtype=np.float64)))
                    )
                    mixture_rms = float(
                        np.sqrt(
                            np.mean(
                                np.square(mixture_scaled, dtype=np.float64)
                            )
                        )
                    )
                    # When residual recovery reaches four speakers and leaves
                    # only a small fraction of the mixture unexplained, later
                    # blind peeling mostly amplifies separation artifacts.
                    # A still-substantial residual can contain real speakers
                    # that the fixed three-stream frontend did not cover.
                    if residual_rms <= 0.15 * mixture_rms:
                        allow_voxlock_residual = False
            except (BvrError, RuntimeError, ValueError, OSError) as exc:
                warnings.append(f"sepformer_residual_pass_failed:{exc}")

        using_windowed_separation = False
        window_length = round(
            _WINDOWED_SEPARATION_WINDOW_SECONDS * self.sample_rate
        )
        if (
            blind_separator is not None
            and cfg.num_speakers == -1
            and not cfg.continuous_sepformer_stems
            and allow_voxlock_residual
            and len(mixture_scaled) > window_length
            and not (len(candidates) <= 2 and estimated_target <= 2)
        ):
            pre_voxlock_residual_ratio = _relative_rms(
                residual, mixture_scaled
            )
            if pre_voxlock_residual_ratio > 0.12:
                try:
                    windowed_candidates, windowed_silhouette = (
                        self._separate_speakers_in_windows(mixture_scaled)
                    )
                    if self._should_retry_short_windows(
                        len(windowed_candidates),
                        windowed_silhouette,
                        self.config.max_speakers,
                    ):
                        variants = [
                            (windowed_candidates, windowed_silhouette)
                        ]
                        for candidate_window, candidate_hop in (
                            (6.0, 3.0),
                            (4.0, 2.0),
                            (3.0, 1.5),
                            (2.5, 1.25),
                        ):
                            short_candidates, short_silhouette = (
                                self._separate_speakers_in_windows(
                                    mixture_scaled,
                                    window_seconds=candidate_window,
                                    hop_seconds=candidate_hop,
                                )
                            )
                            if short_candidates:
                                variants.append(
                                    (short_candidates, short_silhouette)
                                )
                        if self._should_try_dense_overlap_window(
                            [len(item[0]) for item in variants]
                        ):
                            dense_candidates, dense_silhouette = (
                                self._separate_speakers_in_windows(
                                    mixture_scaled,
                                    window_seconds=(
                                        _WINDOWED_DENSE_WINDOW_SECONDS
                                    ),
                                    hop_seconds=_WINDOWED_DENSE_HOP_SECONDS,
                                )
                            )
                            if dense_candidates:
                                variants.append(
                                    (dense_candidates, dense_silhouette)
                                )
                        windowed_candidates, windowed_silhouette = (
                            self._select_windowed_result(
                                variants,
                                max_speakers=self.config.max_speakers,
                            )
                        )
                    if (
                        windowed_candidates
                        and self._should_use_windowed_separation(
                            full_count=len(candidates),
                            windowed_count=len(windowed_candidates),
                            diarization_count=estimated_target,
                            residual_ratio=pre_voxlock_residual_ratio,
                            windowed_silhouette=windowed_silhouette,
                        )
                    ):
                        for windowed_candidate in windowed_candidates:
                            windowed_candidate.cluster_id = next_cluster_id
                            next_cluster_id += 1
                        candidates = windowed_candidates
                        residual = mixture_scaled.copy()
                        for windowed_candidate in candidates:
                            residual = residual - windowed_candidate.audio
                        allow_voxlock_residual = False
                        using_windowed_separation = True
                        frontend_candidates = list(candidates)
                except (BvrError, RuntimeError, ValueError, OSError) as exc:
                    warnings.append(f"windowed_speaker_separation_failed:{exc}")

        # Blind peeling proposes the dominant voice first. Before touching the
        # residual, match it to an anonymous diarization prototype and gate
        # inconsistent regions so extraction errors do not cascade.
        attempts = 0
        if (
            self._extractor is not None
            and cfg.enable_blind_speaker_discovery
            and allow_voxlock_residual
        ):
            max_attempts = min(cfg.max_speakers + 2, 10)
            while attempts < max_attempts and len(candidates) < pool_limit:
                attempts += 1
                residual_level = rms_dbfs(residual)
                if residual_level is None or residual_level < -48.0:
                    break
                if not self._has_unresolved_speech(residual):
                    break
                proposed = self._extractor.extract(residual, reference=None)
                candidate = self._analyze_candidate(proposed, "voxlock:blind_peel")
                if candidate is None:
                    break
                candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                    candidate, prototypes
                )
                if gated_ok is True and matched_cluster is not None:
                    covered_clusters.add(matched_cluster)
                elif gated_ok is False:
                    crosstalk_fallbacks += 1
                # Only remove speech accepted into this candidate. Subtracting
                # the raw VoxLock proposal here would also erase regions that
                # gating identified as other speakers' leakage and prevent
                # the next blind pass from discovering them.
                residual = residual - candidate.audio
                if (
                    len(frontend_candidates) >= 3
                    and not self._is_novel_residual_candidate(
                        candidate.embedding, frontend_candidates
                    )
                ):
                    continue
                next_cluster_id = self._store_blind_candidate(
                    candidate,
                    candidates,
                    prototypes,
                    diarization_cluster_ids,
                    next_cluster_id,
                )

            # Automatic VoxLock enrollment only picks a loud window near the
            # beginning of its input. Once the dominant voices are removed,
            # later or quieter participants can still be present in the
            # residual even though auto-enrollment no longer produces a valid
            # candidate. Re-seed extraction from residual VAD anchors across
            # the entire timeline instead of stopping immediately.
            tried_anchors: set[int] = set()
            while attempts < max_attempts and len(candidates) < pool_limit:
                normalized_residual = normalize_level(
                    residual,
                    target_rms_dbfs=self._engine_config.target_rms_dbfs,
                    peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
                )
                vad_segments = self._segmenter.segments(
                    normalized_residual, self.sample_rate
                )
                options = [
                    segment
                    for segment in vad_segments
                    if segment.end_sample > segment.start_sample
                    and segment.start_sample not in tried_anchors
                ]
                if not options:
                    break

                scored_options = [
                    (
                        self._residual_anchor_score(
                            normalized_residual, segment
                        ),
                        segment,
                    )
                    for segment in options
                ]
                anchor = max(scored_options, key=lambda item: item[0])[1]
                tried_anchors.add(anchor.start_sample)
                attempts += 1
                reference = self._build_reference(
                    residual,
                    [
                        DiarizationSegment(
                            start=anchor.start_sample / self.sample_rate,
                            end=anchor.end_sample / self.sample_rate,
                            speaker=0,
                        )
                    ],
                )
                if reference is None:
                    continue
                proposed = self._extractor.extract(residual, reference=reference)
                candidate = self._analyze_candidate(
                    proposed, "voxlock:residual_anchor"
                )
                if candidate is None:
                    continue
                candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                    candidate, prototypes
                )
                if gated_ok is True and matched_cluster is not None:
                    covered_clusters.add(matched_cluster)
                elif gated_ok is False:
                    crosstalk_fallbacks += 1
                residual = residual - candidate.audio
                if (
                    len(frontend_candidates) >= 3
                    and not self._is_novel_residual_candidate(
                        candidate.embedding, frontend_candidates
                    )
                ):
                    continue
                next_cluster_id = self._store_blind_candidate(
                    candidate,
                    candidates,
                    prototypes,
                    diarization_cluster_ids,
                    next_cluster_id,
                )

        # Diarization references are safe only when they come from a speaker's
        # solo intervals. Full-segment references from a continuous overlap are
        # contaminated by the dominant voice and would extract the same speaker
        # twice. Each extracted result must agree with its anonymous cluster
        # prototype before it is subtracted from the residual.
        if (
            self._extractor is not None
            and diarization is not None
            and len(candidates) < target_count
            and (allow_voxlock_residual or prefer_diarization_extraction)
        ):
            assert reference_diarization is not None
            all_segments = list(reference_diarization.segments)
            for speaker, segments in sorted(
                reference_diarization.by_speaker().items(),
                key=lambda item: min(seg.start for seg in item[1]),
            ):
                if len(candidates) >= target_count:
                    break
                if speaker in covered_clusters:
                    continue
                solo = self._solo_segments(all_segments, speaker)
                if sum(item.duration for item in solo) < 0.5:
                    continue
                reference = self._build_reference(residual, solo)
                if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                    continue
                proposed = self._extractor.extract(residual, reference=reference)
                candidate = self._analyze_candidate(
                    proposed, f"diarization:{speaker}+voxlock"
                )
                if candidate is None:
                    continue
                target = prototypes.get(speaker)
                if target is not None:
                    rivals = [
                        vector
                        for item_id, vector in prototypes.items()
                        if item_id != speaker
                    ]
                    similarity, competitor, _margin = self._target_match(
                        candidate.embedding, target, rivals
                    )
                    candidate.cluster_id = speaker
                    candidate.cluster_similarity = similarity
                    candidate.competitor_similarity = competitor
                    if not self._whole_track_matches(similarity):
                        mismatch_rejections += 1
                        continue
                    gated = self._gate_candidate_regions(
                        candidate, target, rivals
                    )
                    minimum_kept = max(
                        cfg.min_speaker_track_seconds,
                        0.55 * candidate.duration,
                    )
                    if gated is not None and gated.duration >= minimum_kept:
                        candidate = gated
                    else:
                        crosstalk_fallbacks += 1
                else:
                    candidate.cluster_id = speaker
                if (
                    len(frontend_candidates) >= 3
                    and not self._is_novel_residual_candidate(
                        candidate.embedding, frontend_candidates
                    )
                ):
                    continue
                residual = residual - candidate.audio
                covered_clusters.add(speaker)
                duplicate = self._duplicate_index(candidate, candidates)
                if duplicate is None:
                    candidates.append(candidate)
                else:
                    existing = candidates[duplicate]
                    if existing.cluster_id is None:
                        candidate.cluster_id = speaker
                    merged = self._merge_candidates(existing, candidate)
                    if (
                        existing.cluster_id is not None
                        and existing.cluster_id not in diarization_cluster_ids
                        and existing.cluster_id in prototypes
                    ):
                        prototypes[existing.cluster_id] = merged.embedding
                    candidates[duplicate] = merged

        # Without a separation backend, diarization can still produce non-overlap
        # region-slice tracks and remove those regions from the background.
        if self._extractor is None and diarization is not None:
            for speaker, segments in sorted(
                diarization.by_speaker().items(),
                key=lambda item: min(seg.start for seg in item[1]),
            ):
                if (
                    sum(segment.duration for segment in segments)
                    < cfg.min_speaker_track_seconds
                ):
                    continue
                intervals = [(segment.start, segment.end) for segment in segments]
                proposed = _fade_regions(
                    mixture_scaled, self.sample_rate, intervals, fade_ms=cfg.fade_ms
                )
                candidate = self._analyze_candidate(proposed, f"diarization:{speaker}")
                if candidate is not None:
                    candidate.cluster_id = speaker
                    target = prototypes.get(speaker)
                    if target is not None:
                        rivals = [
                            vector
                            for item_id, vector in prototypes.items()
                            if item_id != speaker
                        ]
                        similarity, competitor, _ = self._target_match(
                            candidate.embedding, target, rivals
                        )
                        candidate.cluster_similarity = similarity
                        candidate.competitor_similarity = competitor
                    candidates.append(candidate)
            union = merge_intervals(
                [(segment.start, segment.end) for segment in diarization.segments]
            )
            speech_mask = _fade_regions(
                mixture_scaled, self.sample_rate, union, fade_ms=cfg.fade_ms
            )
            residual = mixture_scaled - speech_mask

        if not using_windowed_separation:
            candidates = self._select_final_candidates(
                candidates, estimated_target
            )

        cluster_winners: dict[int, tuple[tuple[float, float], int]] = {}
        for candidate in candidates:
            if candidate.cluster_id is None:
                continue
            score = (
                candidate.cluster_similarity
                if candidate.cluster_similarity is not None
                else -1.0,
                candidate.duration,
            )
            current = cluster_winners.get(candidate.cluster_id)
            if current is None or score > current[0]:
                cluster_winners[candidate.cluster_id] = (score, id(candidate))
        used_clusters: set[int] = set()
        for candidate in sorted(candidates, key=lambda item: item.start):
            current_cluster = candidate.cluster_id
            winner = (
                cluster_winners.get(current_cluster)
                if current_cluster is not None
                else None
            )
            if (
                current_cluster is not None
                and current_cluster not in used_clusters
                and winner is not None
                and winner[1] == id(candidate)
            ):
                used_clusters.add(current_cluster)
                continue
            candidate.cluster_id = next_cluster_id
            next_cluster_id += 1
            candidate.cluster_similarity = None
            candidate.competitor_similarity = None

        if mismatch_rejections:
            warnings.append(
                f"extraction_cluster_mismatch:{mismatch_rejections}"
            )
        if crosstalk_fallbacks:
            warnings.append(f"crosstalk_gate_fallbacks:{crosstalk_fallbacks}")

        self._assign_known_identities(candidates)
        ambiguous_identities = sum(
            candidate.identity_ambiguous for candidate in candidates
        )
        if ambiguous_identities:
            warnings.append(f"ambiguous_speaker_identities:{ambiguous_identities}")
        candidates = self._deduplicate_known(candidates)
        candidates.sort(key=lambda item: item.start)
        return candidates, residual, warnings

    def _has_unresolved_speech(self, residual: np.ndarray) -> bool:
        if len(residual) == 0:
            return False
        normalized = normalize_level(
            residual,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        segments = self._segmenter.segments(normalized, self.sample_rate)
        required = int(self.config.min_speaker_track_seconds * self.sample_rate)
        excerpts = []
        remaining = int(5.0 * self.sample_rate)
        for segment in segments:
            take = min(remaining, segment.end_sample - segment.start_sample)
            if take > 0:
                excerpts.append(
                    normalized[segment.start_sample : segment.start_sample + take]
                )
                remaining -= take
            if remaining <= 0:
                break
        if not excerpts or sum(len(item) for item in excerpts) < required:
            return False
        combined = np.concatenate(excerpts)
        if self._semantic is None:
            return True
        assessment = self._semantic.assess(combined, self.sample_rate)
        return bool(
            assessment.speech_probability >= self.config.semantic_speech_threshold
            and assessment.speech_probability >= assessment.interference_probability
        )

    def _speech_rendered_tracks(
        self,
        candidates: list[_SpeechCandidate],
        gain: float,
        duration: float,
    ) -> list[_RenderedTrack]:
        rendered: list[_RenderedTrack] = []
        unknown_number = 0
        used_ids: set[str] = set()
        for candidate in candidates:
            if candidate.speaker_id:
                base_id = f"speech.{candidate.speaker_id}"
                label = f"Speech · {candidate.display_name or candidate.speaker_id}"
                kind = TrackKind.SPEECH
                track_speaker = candidate.speaker_id
                display_name = candidate.display_name
            else:
                unknown_number += 1
                base_id = f"speech.speaker_{unknown_number:02d}"
                label = f"Speaker {unknown_number:02d}"
                kind = TrackKind.SPEECH
                track_speaker = None
                display_name = None
            track_id = base_id
            suffix = 2
            while track_id in used_ids:
                track_id = f"{base_id}.{suffix}"
                suffix += 1
            used_ids.add(track_id)
            clips = tuple(
                TimelineClip(
                    start_ms=max(0, round(start * 1000)),
                    end_ms=min(round(duration * 1000), round(end * 1000)),
                    labels=(
                        "speech",
                        "known_speaker" if candidate.speaker_id else "unknown_speaker",
                    ),
                    confidence=float(confidence),
                )
                for start, end, confidence in candidate.clips
            )
            notes = [f"origin={','.join(candidate.origins)}"]
            if candidate.cluster_id is not None:
                notes.append(f"speaker_cluster={candidate.cluster_id}")
            if candidate.cluster_similarity is not None:
                notes.append(
                    f"cluster_similarity={candidate.cluster_similarity:.3f}"
                )
            if candidate.competitor_similarity is not None:
                notes.append(
                    f"competitor_similarity={candidate.competitor_similarity:.3f}"
                )
            if candidate.crosstalk_gated_seconds > 0.0:
                notes.append(
                    f"crosstalk_gated_seconds={candidate.crosstalk_gated_seconds:.3f}"
                )
            if candidate.identity_ambiguous:
                notes.append("identity withheld: top candidates are too close")
            if "accompaniment_projection" in candidate.origins:
                notes.append("per-turn fitted accompaniment projection removed")
            if "embedding_unavailable_conservative_group" in candidate.origins:
                notes.append(
                    "turn embedding unavailable; grouped conservatively to avoid extra speakers"
                )
            if candidate.audio is not None:
                music_first_origin = any(
                    item.startswith("spleeter:") for item in candidate.origins
                )
                notes.append(
                    "music-first vocal stem; target-speaker isolated"
                    if music_first_origin
                    and any("voxlock" in item for item in candidate.origins)
                    else "music-first vocal stem; overlap separated"
                    if music_first_origin
                    and any(
                        item.startswith("sepformer:") for item in candidate.origins
                    )
                    else "music-first vocal stem grouped by turn embedding"
                    if music_first_origin
                    else "target-speaker isolated"
                    if any("voxlock" in item for item in candidate.origins)
                    else "blind source separated"
                    if any(item.startswith("sepformer:") for item in candidate.origins)
                    else "region slice"
                )
            models: list[str] = []
            if any(item.startswith("diarization:") for item in candidate.origins):
                models.extend(
                    ("pyannote-segmentation-3.0", self.config.diarization_embedding)
                )
            if any("voxlock" in item for item in candidate.origins):
                models.append("voxlock")
            if any(item.startswith("sepformer:") for item in candidate.origins):
                models.append("sepformer-libri3mix")
            if any(item.startswith("spleeter:") for item in candidate.origins):
                models.extend(("spleeter", "audio-tagger"))
            # Candidate analysis always extracts a voiceprint for consistency,
            # duplicate suppression, and optional gallery identity mapping.
            models.append(self.config.voiceprint_model)
            rendered.append(
                _RenderedTrack(
                    track_id=track_id,
                    kind=kind,
                    label=label,
                    audio=np.ascontiguousarray(
                        candidate.audio / gain, dtype=np.float32
                    ),
                    render_mode=(
                        RenderMode.SEPARATED_STEM
                        if any(
                            "voxlock" in item
                            or item.startswith(("sepformer:", "spleeter:"))
                            for item in candidate.origins
                        )
                        else RenderMode.REGION_SLICE
                    ),
                    clips=clips,
                    confidence=candidate.confidence,
                    speaker_id=track_speaker,
                    display_name=display_name,
                    identity_score=candidate.identity_score,
                    models=tuple(dict.fromkeys(models)),
                    notes=tuple(notes),
                )
            )
        return rendered

    def _background_tracks(
        self,
        residual_scaled: np.ndarray,
        mixture_scaled: np.ndarray,
        gain: float,
        duration: float,
    ) -> tuple[list[_RenderedTrack], list[str]]:
        cfg = self.config
        warnings: list[str] = []
        music_first = getattr(self, "_music_first_state", None)
        residual_level = rms_dbfs(residual_scaled)
        has_background = residual_level is not None and residual_level >= -55.0
        if not has_background and music_first is None:
            return [], warnings
        rendered: list[_RenderedTrack] = []
        background_original = np.ascontiguousarray(
            residual_scaled / gain, dtype=np.float32
        )
        frames: list[SoundscapeFrame] = []
        mixture_frames: list[SoundscapeFrame] = []
        regions: list[EventRegion] = []
        vocals_scaled = accompaniment_scaled = None
        if self._semantic is not None:
            analyzer = SoundscapeAnalyzer(
                self._semantic,
                window_seconds=cfg.event_window_seconds,
                hop_seconds=cfg.event_hop_seconds,
                confidence_threshold=cfg.event_threshold,
            )
            mixture_frames = (
                list(music_first.mixture_frames)
                if music_first is not None
                else analyzer.frames(mixture_scaled, self.sample_rate)
            )
            frames = (
                analyzer.frames(residual_scaled, self.sample_rate)
                if has_background
                else []
            )
            regions = smooth_and_merge_frames(frames)
            support_threshold = max(0.20, cfg.event_threshold * 0.8)
            supported_regions: list[EventRegion] = []
            for region in regions:
                if region.family == "unknown":
                    supported_regions.append(region)
                    continue
                families = (
                    {"music", "singing"}
                    if region.family in {"music", "singing"}
                    else {region.family}
                )
                supported = False
                for mixture_frame in mixture_frames:
                    overlap = min(region.end, mixture_frame.end) - max(
                        region.start, mixture_frame.start
                    )
                    if overlap <= 0.05:
                        continue
                    scores = dict(mixture_frame.scores)
                    if any(
                        scores.get(name, 0.0) >= support_threshold for name in families
                    ):
                        supported = True
                        break
                if supported:
                    supported_regions.append(region)
            regions = supported_regions
        if music_first is not None:
            vocals_scaled = music_first.vocals_scaled
            accompaniment_scaled = music_first.accompaniment_scaled
        elif self._music is not None:
            try:
                _, full_accompaniment = self._music.separate(
                    mixture_scaled, self.sample_rate
                )
                residual_vocals, _ = self._music.separate(
                    residual_scaled, self.sample_rate
                )
                vocals_scaled = residual_vocals
                accompaniment_scaled = full_accompaniment
            except (ModelError, OSError, RuntimeError, ValueError) as exc:
                warnings.append(f"music_separation_failed:{type(exc).__name__}")
        full_duration_ms = round(duration * 1000)
        background_clips = (
            tuple(
                TimelineClip(
                    start_ms=max(0, round(region.start * 1000)),
                    end_ms=min(full_duration_ms, round(region.end * 1000)),
                    labels=(region.family, *[label for label, _ in region.events[:2]]),
                    confidence=region.confidence,
                )
                for region in regions
            )
            if regions
            else (
                TimelineClip(
                    0, full_duration_ms, labels=("background",), confidence=1.0
                ),
            )
        )
        if has_background:
            background_models = (
                music_first.background_models
                if music_first is not None
                else tuple(
                    ("voxlock",)
                    if getattr(self, "_extractor", None) is not None
                    else ()
                )
            )
            background_notes = (
                (
                    (
                        "music-first residual: master minus speech tracks and vocal music; "
                        "fitted accompaniment remains intentionally"
                    ),
                )
                if music_first is not None
                else (
                    "residual mixture; may contain overlapping unseparated background sources",
                )
            )
            rendered.append(
                _RenderedTrack(
                    track_id="background",
                    kind=TrackKind.BACKGROUND,
                    label="Background residual after speech extraction",
                    audio=background_original,
                    render_mode=RenderMode.RESIDUAL_MIX,
                    clips=background_clips,
                    confidence=1.0,
                    models=background_models,
                    notes=background_notes,
                )
            )

        def intervals_for(*families: str) -> list[tuple[float, float]]:
            return [
                (region.start, region.end)
                for region in regions
                if region.family in families
                and region.duration >= cfg.min_event_track_seconds
            ]

        def region_conf(families: set[str]) -> float:
            values = [
                region.confidence
                for region in regions
                if region.family in families
                and region.duration >= cfg.min_event_track_seconds
            ]
            return float(sum(values) / len(values)) if values else 0.0

        def labels_for(families: set[str]) -> tuple[str, ...]:
            values: list[str] = []
            for region in regions:
                if region.family in families:
                    values.extend(label for label, _ in region.events[:2])
            return tuple(dict.fromkeys(values))[:5]

        music_intervals = intervals_for("music", "singing")
        if music_first is not None:
            music_intervals = merge_intervals(
                [*music_intervals, *music_first.music_intervals],
                max_gap_seconds=max(0.0, cfg.event_hop_seconds),
            )
        singing_intervals = (
            list(music_first.vocal_music_intervals)
            if music_first is not None
            else intervals_for("singing")
        )
        animal_intervals = intervals_for("animal")
        environment_intervals = intervals_for("environment")

        def make_track(
            track_id: str,
            kind: TrackKind,
            label: str,
            intervals: list[tuple[float, float]],
            source_scaled: np.ndarray | None,
            families: set[str],
            models: tuple[str, ...],
            notes: tuple[str, ...] = (),
            *,
            label_names: tuple[str, ...] | None = None,
            confidence_override: float | None = None,
        ) -> None:
            if not intervals:
                return
            source = source_scaled if source_scaled is not None else residual_scaled
            merged = merge_intervals(intervals)
            masked_scaled = _fade_regions(
                source, self.sample_rate, merged, fade_ms=cfg.fade_ms
            )
            masked_level = _active_rms_dbfs(
                masked_scaled,
                self.sample_rate,
                merged,
            )
            keep_subtracted_vocal_music = (
                music_first is not None and track_id == "music.vocals"
            )
            if (
                masked_level is None or masked_level < -52.0
            ) and not keep_subtracted_vocal_music:
                return
            track_confidence = (
                confidence_override
                if confidence_override is not None
                else region_conf(families)
            )
            clips = tuple(
                TimelineClip(
                    start_ms=max(0, round(start * 1000)),
                    end_ms=min(full_duration_ms, round(end * 1000)),
                    labels=(
                        track_id,
                        *(
                            label_names
                            if label_names is not None
                            else labels_for(families)
                        ),
                    ),
                    confidence=track_confidence,
                )
                for start, end in merged
            )
            rendered.append(
                _RenderedTrack(
                    track_id=track_id,
                    kind=kind,
                    label=label,
                    audio=np.ascontiguousarray(masked_scaled / gain, dtype=np.float32),
                    render_mode=(
                        RenderMode.SEPARATED_STEM
                        if source_scaled is not None
                        else RenderMode.REGION_SLICE
                    ),
                    clips=clips,
                    confidence=track_confidence,
                    models=models,
                    notes=notes,
                )
            )

        music_models = (
            ("audio-tagger", "spleeter")
            if accompaniment_scaled is not None
            else (("audio-tagger",) if self._semantic is not None else ())
        )
        music_notes = (
            (
                "music-first fitted Spleeter accompaniment; parallel view outside the reconstruction sum"
                if music_first is not None
                else "Spleeter accompaniment masked to music regions",
            )
            if accompaniment_scaled is not None
            else (
                "background region slice; music is not source-separated from overlapping events",
            )
        )
        music_confidence = region_conf({"music", "singing"})
        if music_first is not None and music_confidence <= 0.0:
            music_confidence = music_first.music_confidence
        make_track(
            "music",
            TrackKind.MUSIC,
            "Music accompaniment",
            music_intervals,
            accompaniment_scaled,
            {"music", "singing"},
            music_models,
            music_notes,
            confidence_override=music_confidence,
        )
        make_track(
            "music.vocals",
            TrackKind.MUSIC_VOCALS,
            "Singing / vocal music",
            singing_intervals,
            vocals_scaled,
            {"singing"},
            ("audio-tagger", "spleeter")
            if vocals_scaled is not None
            else ("audio-tagger",),
            (
                (
                    (
                        "music-first Spleeter vocal stem classified as singing; subtracted from background"
                        if music_first is not None
                        else "Spleeter vocal stem masked to singing regions"
                    ),
                )
                if vocals_scaled is not None
                else ("background region slice",)
            ),
            label_names=("vocal_music", "singing"),
            confidence_override=(
                music_first.vocal_music_confidence
                if music_first is not None
                else None
            ),
        )
        make_track(
            "animal",
            TrackKind.ANIMAL,
            "Animal calls",
            animal_intervals,
            None,
            {"animal"},
            ("audio-tagger",),
            (
                "region-isolated from background residual; not separated from overlapping sounds",
            ),
        )
        make_track(
            "environment",
            TrackKind.ENVIRONMENT,
            "Environment and effects",
            environment_intervals,
            None,
            {"environment"},
            ("audio-tagger",),
            (
                "region-isolated from background residual; not separated from overlapping sounds",
            ),
        )
        safe_gain = gain if gain > 1e-12 else 1.0
        speech_evidence_seconds = 0.0
        for frame in frames:
            if not (
                frame.speech_probability >= 0.65
                and frame.speech_probability > frame.confidence + 0.10
            ):
                continue
            frame_level = _active_rms_dbfs(
                residual_scaled / safe_gain,
                self.sample_rate,
                [(frame.start, frame.end)],
            )
            if frame_level is not None and frame_level >= -55.0:
                speech_evidence_seconds += frame.end - frame.start
        if speech_evidence_seconds >= max(1.5, cfg.min_speaker_track_seconds):
            warnings.append("possible_unresolved_speech_in_background")
        if music_first is not None and any(
            end - start > 0.0 for start, end in music_first.unclassified_intervals
        ):
            warnings.append("possible_unresolved_vocal_activity_in_background")
        return rendered, list(dict.fromkeys(warnings))

    def decompose(
        self,
        source: AudioInput,
        output_dir: Path | str,
        *,
        source_name: str | None = None,
    ) -> TimelineProject:
        cfg = self.config
        started = time.monotonic()
        output = Path(output_dir).expanduser()
        if output.exists() and any(output.iterdir()) and not self.config.overwrite:
            raise BvrError(f"输出目录非空：{output}；如需覆盖请显式启用 overwrite")
        if output.exists() and self.config.overwrite:
            tracks_path = output / "tracks"
            if tracks_path.is_dir():
                shutil.rmtree(tracks_path)
            for name in ("master.wav", "timeline.json"):
                (output / name).unlink(missing_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        master = load_master_audio(source)
        analysis = load_audio(source, target_rate=self.sample_rate)
        mixture = analysis.samples
        mixture_scaled, gain = _normalized_with_gain(mixture)
        duration = master.duration_seconds

        candidates, residual_scaled, speech_warnings = self._extract_speech_tracks(
            mixture_scaled
        )
        rendered_tracks: list[_RenderedTrack] = []
        rendered_tracks.extend(self._speech_rendered_tracks(candidates, gain, duration))
        warnings = list(speech_warnings)
        if self._blind_separation_warning:
            warnings.append(self._blind_separation_warning)
        if self._gallery_warning:
            warnings.append(self._gallery_warning)
        background_tracks, background_warnings = self._background_tracks(
            residual_scaled, mixture_scaled, gain, duration
        )
        rendered_tracks.extend(background_tracks)
        warnings.extend(background_warnings)
        music_first = getattr(self, "_music_first_state", None)

        master_path = output / "master.wav"
        sf.write(master_path, master.samples, master.sample_rate, subtype="PCM_24")
        tracks_dir = output / "tracks"
        tracks_dir.mkdir(parents=True, exist_ok=True)
        full_duration_ms = round(duration * 1000)
        master_track = Track(
            track_id="master",
            kind=TrackKind.MASTER,
            label="Original decoded mix",
            file="master.wav",
            sample_rate=master.sample_rate,
            channels=master.channels,
            duration_ms=full_duration_ms,
            render_mode=RenderMode.ORIGINAL_MASTER,
            clips=(
                TimelineClip(0, full_duration_ms, labels=("master",), confidence=1.0),
            ),
            confidence=1.0,
            rms_dbfs=rms_dbfs(np.mean(master.samples, axis=1)),
            peak_dbfs=peak_dbfs(np.mean(master.samples, axis=1)),
            notes=("unedited decoded source; all derived tracks align to t=0",),
        )
        tracks: list[Track] = [master_track]
        for item in rendered_tracks:
            output_audio = _resample_to_master(item.audio, self.sample_rate, master)
            output_audio = np.clip(output_audio, -1.0, 1.0).astype(
                np.float32, copy=False
            )
            relative = f"tracks/{item.track_id}.wav"
            sf.write(
                output / relative, output_audio, master.sample_rate, subtype="PCM_24"
            )
            tracks.append(
                Track(
                    track_id=item.track_id,
                    kind=item.kind,
                    label=item.label,
                    file=relative,
                    sample_rate=master.sample_rate,
                    channels=1,
                    duration_ms=full_duration_ms,
                    render_mode=item.render_mode,
                    clips=item.clips,
                    speaker_id=item.speaker_id,
                    display_name=item.display_name,
                    confidence=float(np.clip(item.confidence, 0.0, 1.0)),
                    identity_score=item.identity_score,
                    rms_dbfs=rms_dbfs(output_audio),
                    peak_dbfs=peak_dbfs(output_audio),
                    models=item.models,
                    notes=item.notes,
                )
            )
        used_models = tuple(
            dict.fromkeys(model for track in tracks for model in track.models)
        )
        project = TimelineProject(
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            source_name=source_name
            or (Path(source).name if isinstance(source, (str, Path)) else "audio"),
            duration_ms=full_duration_ms,
            sample_rate=master.sample_rate,
            channels=master.channels,
            master_file="master.wav",
            tracks=tuple(tracks),
            warnings=tuple(dict.fromkeys(warnings)),
            models=used_models,
            processing_seconds=round(time.monotonic() - started, 3),
            metadata={
                "analysis_sample_rate": self.sample_rate,
                "max_speakers": cfg.max_speakers,
                "speaker_count_estimated": cfg.num_speakers == -1,
                "speakers_extracted": len(candidates),
                "separation_route": (
                    f"music_first:{music_first.route}"
                    if music_first is not None
                    else "conventional"
                ),
                "music_first_reconstruction_error": (
                    round(music_first.reconstruction_error, 6)
                    if music_first is not None
                    else None
                ),
                "music_first_speech_turns": (
                    music_first.speech_turns if music_first is not None else None
                ),
                "music_first_vocal_music_intervals": (
                    [list(interval) for interval in music_first.vocal_music_intervals]
                    if music_first is not None
                    else []
                ),
                "music_first_unclassified_intervals": (
                    [list(interval) for interval in music_first.unclassified_intervals]
                    if music_first is not None
                    else []
                ),
                "music_first_speaker_similarity": (
                    cfg.music_first_speaker_similarity
                    if music_first is not None
                    else None
                ),
                "music_first_overlap_residual_ratio": (
                    round(music_first.overlap_residual_ratio, 6)
                    if music_first is not None
                    and music_first.overlap_residual_ratio is not None
                    else None
                ),
                "music_first_unresolved_overlap": (
                    music_first.unresolved_overlap
                    if music_first is not None
                    else False
                ),
                "music_first_conservative_embedding_groups": (
                    music_first.conservative_embedding_fallbacks
                    if music_first is not None
                    else 0
                ),
                "blind_speaker_separation_enabled": (
                    self._blind_separator is not None
                ),
                "blind_speaker_separation_model": (
                    "sepformer-libri3mix"
                    if self._blind_separator is not None
                    else None
                ),
                "continuous_sepformer_stems": cfg.continuous_sepformer_stems,
                "background_separated": any(
                    track.kind is TrackKind.BACKGROUND for track in tracks
                ),
                "normalization_gain": round(gain, 8),
                "diarization_enabled": self._diarizer is not None,
                "diarization_embedding": (
                    cfg.diarization_embedding if self._diarizer is not None else None
                ),
                "diarization_cluster_threshold": (
                    cfg.cluster_threshold if self._diarizer is not None else None
                ),
                "speaker_count_mode": (
                    cfg.speaker_count_mode if self._diarizer is not None else None
                ),
                "min_speaker_eigengap": (
                    cfg.min_speaker_eigengap
                    if self._diarizer is not None
                    else None
                ),
                "diarization_boundary_padding_seconds": (
                    cfg.diarization_boundary_padding_seconds
                    if self._diarizer is not None
                    else None
                ),
                "extraction_consistency_enabled": (
                    cfg.enforce_extraction_consistency
                ),
                "crosstalk_gating_enabled": cfg.enable_crosstalk_gating,
                "crosstalk_gated_seconds": round(
                    sum(
                        candidate.crosstalk_gated_seconds
                        for candidate in candidates
                    ),
                    3,
                ),
                "voiceprint_model": cfg.voiceprint_model,
            },
        )
        (output / "timeline.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return project
