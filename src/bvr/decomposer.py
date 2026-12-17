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
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly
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
from .soundscape import EventRegion, SoundscapeAnalyzer, smooth_and_merge_frames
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
_WINDOWED_MIN_STEM_CORRELATION = 0.15
_WINDOWED_MIN_STEM_RMS_RATIO = 0.01
_WINDOWED_MIN_CLUSTER_SCORE = 0.5
_WINDOWED_WEIGHT_POWER = 32.0
_WINDOWED_RECALL_WEIGHT = 0.8
_WINDOWED_DENSE_WINDOW_SECONDS = 4.0
_WINDOWED_DENSE_HOP_SECONDS = 1.0
_WINDOWED_DENSE_MAX_CANDIDATES = 5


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
                or correlation_balance >= 0.75
                or max_pair_similarity < 0.80
            ):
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
            if start not in starts:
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
            correlations: list[float] = []
            for stem in raw_stems:
                centered = remove_dc(stem).astype(np.float64)
                rms_values.append(
                    float(np.sqrt(np.mean(centered * centered)))
                )
                correlations.append(
                    abs(float(np.dot(centered, mixture64)))
                    / max(
                        1e-12,
                        float(np.linalg.norm(centered)) * mixture_norm,
                    )
                )
            max_rms = max(rms_values, default=0.0)
            for stem, correlation, rms in zip(
                raw_stems, correlations, rms_values
            ):
                if (
                    correlation < _WINDOWED_MIN_STEM_CORRELATION
                    or rms < _WINDOWED_MIN_STEM_RMS_RATIO * max_rms
                ):
                    continue
                array = np.asarray(stem, dtype=np.float32).reshape(-1)
                if len(array) < len(segment):
                    array = np.pad(array, (0, len(segment) - len(array)))
                array = np.ascontiguousarray(array[: len(segment)])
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
            return True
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
            return (
                silhouette + _WINDOWED_RECALL_WEIGHT * count / denominator,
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
        prototypes = (
            self._diarization_prototypes(mixture_scaled, diarization)
            if diarization is not None
            else {}
        )
        diarization_cluster_ids = set(prototypes)
        next_cluster_id = max(prototypes, default=-1) + 1
        covered_clusters: set[int] = set()
        mismatch_rejections = 0
        crosstalk_fallbacks = 0
        estimated_target = (
            int(diarization.num_speakers) if diarization is not None else 0
        )
        target_count = min(
            cfg.max_speakers,
            cfg.num_speakers
            if cfg.num_speakers > 0
            else (estimated_target if estimated_target > 0 else cfg.max_speakers),
        )
        # Diarization supplies the baseline speaker count, but blind peeling is
        # also allowed to surface independent speakers that were missing from
        # the non-overlap diarization evidence.
        pool_limit = cfg.max_speakers + 2

        allow_voxlock_residual = True
        frontend_candidates: list[_SpeechCandidate] = []
        blind_separator = getattr(self, "_blind_separator", None)
        if blind_separator is not None:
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
            and allow_voxlock_residual
        ):
            all_segments = list(diarization.segments)
            for speaker, segments in sorted(
                diarization.by_speaker().items(),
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
            if candidate.audio is not None:
                notes.append(
                    "target-speaker isolated"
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
                            "voxlock" in item or item.startswith("sepformer:")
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
        residual_level = rms_dbfs(residual_scaled)
        if residual_level is None or residual_level < -55.0:
            return [], warnings
        rendered: list[_RenderedTrack] = []
        background_original = np.ascontiguousarray(
            residual_scaled / gain, dtype=np.float32
        )
        frames = []
        mixture_frames = []
        regions: list[EventRegion] = []
        vocals_scaled = accompaniment_scaled = None
        if self._semantic is not None:
            analyzer = SoundscapeAnalyzer(
                self._semantic,
                window_seconds=cfg.event_window_seconds,
                hop_seconds=cfg.event_hop_seconds,
                confidence_threshold=cfg.event_threshold,
            )
            mixture_frames = analyzer.frames(mixture_scaled, self.sample_rate)
            frames = analyzer.frames(residual_scaled, self.sample_rate)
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
        if self._music is not None:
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
        rendered.append(
            _RenderedTrack(
                track_id="background",
                kind=TrackKind.BACKGROUND,
                label="Background residual after speech extraction",
                audio=background_original,
                render_mode=RenderMode.RESIDUAL_MIX,
                clips=background_clips,
                confidence=1.0,
                models=("voxlock",) if self._extractor is not None else (),
                notes=(
                    "residual mixture; may contain overlapping unseparated background sources",
                ),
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
        singing_intervals = intervals_for("singing")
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
        ) -> None:
            if not intervals:
                return
            source = source_scaled if source_scaled is not None else residual_scaled
            masked_scaled = _fade_regions(
                source, self.sample_rate, intervals, fade_ms=cfg.fade_ms
            )
            masked_level = rms_dbfs(masked_scaled)
            if masked_level is None or masked_level < -52.0:
                return
            merged = merge_intervals(intervals)
            clips = tuple(
                TimelineClip(
                    start_ms=max(0, round(start * 1000)),
                    end_ms=min(full_duration_ms, round(end * 1000)),
                    labels=(track_id, *labels_for(families)),
                    confidence=region_conf(families),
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
                    confidence=region_conf(families),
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
            ("Spleeter accompaniment masked to music regions",)
            if accompaniment_scaled is not None
            else (
                "background region slice; music is not source-separated from overlapping events",
            )
        )
        make_track(
            "music",
            TrackKind.MUSIC,
            "Music accompaniment",
            music_intervals,
            accompaniment_scaled,
            {"music", "singing"},
            music_models,
            music_notes,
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
                ("Spleeter vocal stem masked to singing regions",)
                if vocals_scaled is not None
                else ("background region slice",)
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
        speech_evidence_seconds = sum(
            frame.end - frame.start
            for frame in frames
            if frame.speech_probability >= 0.65
            and frame.speech_probability > frame.confidence + 0.10
        )
        if speech_evidence_seconds >= max(1.5, cfg.min_speaker_track_seconds):
            warnings.append("possible_unresolved_speech_in_background")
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
                "speakers_extracted": len(candidates),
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
