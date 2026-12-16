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
from dataclasses import dataclass
from datetime import UTC, datetime
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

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
    weighted_aggregate,
)
from .errors import BvrError, GalleryError, ModelError, ModelMismatchError
from .gallery import Gallery
from .models import ModelPaths, ensure_models
from .semantic import SemanticAssessor
from .separation import (
    DiarizationSegment,
    SherpaDiarizer,
    SpleeterSeparator,
    TargetSpeakerExtractor,
)
from .soundscape import EventRegion, SoundscapeAnalyzer, smooth_and_merge_frames
from .timeline import (
    RenderMode,
    TimelineClip,
    TimelineProject,
    Track,
    TrackKind,
    merge_intervals,
)
from .vad import SileroSegmenter


@dataclass(frozen=True)
class DecompositionConfig:
    num_threads: int = 2
    provider: str = "cpu"
    auto_download: bool = True

    num_speakers: int = -1
    max_speakers: int = 4
    voiceprint_model: str = "eres2net_base"
    diarization_embedding: str = "campplus"
    cluster_threshold: float = 0.5
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5
    diarization_boundary_padding_seconds: float = 0.25
    min_speaker_track_seconds: float = 0.6
    min_track_rms_dbfs: float = -40.0
    duplicate_similarity: float = 0.92
    duplicate_waveform_similarity: float = 0.40
    reference_seconds: float = 5.0
    use_full_context_embedding: bool = True

    enable_diarization: bool = True
    enable_target_extraction: bool = True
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
        for name in (
            "cluster_threshold",
            "duplicate_similarity",
            "duplicate_waveform_similarity",
            "event_threshold",
            "semantic_speech_threshold",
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

    @property
    def start(self) -> float:
        return self.clips[0][0] if self.clips else 0.0

    @property
    def duration(self) -> float:
        return sum(end - start for start, end, _ in self.clips)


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
        self.models: ModelPaths = ensure_models(
            self._models_dir,
            include_denoiser=False,
            include_semantic=cfg.enable_event_tracks,
            include_diarization=cfg.enable_diarization,
            include_target_extraction=cfg.enable_target_extraction,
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
        )

    def _duplicate_index(
        self, candidate: _SpeechCandidate, existing: list[_SpeechCandidate]
    ) -> int | None:
        best_index = None
        best_score = self.config.duplicate_similarity
        for index, item in enumerate(existing):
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
        desired = min(
            cfg.max_speakers,
            cfg.num_speakers if cfg.num_speakers > 0 else cfg.max_speakers,
        )

        # Blind peeling extracts the dominant voice first. Subtracting the full
        # VoxLock output exposes quieter or overlapping speakers for the next pass.
        if self._extractor is not None and cfg.enable_blind_speaker_discovery:
            attempts = 0
            max_attempts = min(cfg.max_speakers + 2, 6)
            while attempts < max_attempts and len(candidates) < desired:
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
                residual = residual - proposed
                duplicate = self._duplicate_index(candidate, candidates)
                if duplicate is None:
                    candidates.append(candidate)
                else:
                    candidates[duplicate] = self._merge_candidates(
                        candidates[duplicate], candidate
                    )

        # Diarization references are safe only when they come from a speaker's
        # solo intervals. Full-segment references from a continuous overlap are
        # contaminated by the dominant voice and would extract the same speaker
        # twice. Apply these references to the residual after blind peeling.
        if (
            self._extractor is not None
            and diarization is not None
            and len(candidates) < desired
        ):
            all_segments = list(diarization.segments)
            for speaker, segments in sorted(
                diarization.by_speaker().items(),
                key=lambda item: min(seg.start for seg in item[1]),
            ):
                if len(candidates) >= desired:
                    break
                blockers = [
                    (segment.start, segment.end)
                    for segment in all_segments
                    if segment.speaker != speaker
                ]
                solo: list[DiarizationSegment] = []
                for segment in segments:
                    pieces = [(segment.start, segment.end)]
                    for block_start, block_end in blockers:
                        next_pieces = []
                        for start, end in pieces:
                            if block_end <= start or block_start >= end:
                                next_pieces.append((start, end))
                            else:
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
                residual = residual - proposed
                duplicate = self._duplicate_index(candidate, candidates)
                if duplicate is None:
                    candidates.append(candidate)
                else:
                    candidates[duplicate] = self._merge_candidates(
                        candidates[duplicate], candidate
                    )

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
                    candidates.append(candidate)
            union = merge_intervals(
                [(segment.start, segment.end) for segment in diarization.segments]
            )
            speech_mask = _fade_regions(
                mixture_scaled, self.sample_rate, union, fade_ms=cfg.fade_ms
            )
            residual = mixture_scaled - speech_mask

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
            if candidate.identity_ambiguous:
                notes.append("identity withheld: top candidates are too close")
            if candidate.audio is not None:
                notes.append(
                    "target-speaker isolated"
                    if any("voxlock" in item for item in candidate.origins)
                    else "region slice"
                )
            models: list[str] = []
            if any(item.startswith("diarization:") for item in candidate.origins):
                models.extend(
                    ("pyannote-segmentation-3.0", self.config.diarization_embedding)
                )
            if any("voxlock" in item for item in candidate.origins):
                models.append("voxlock")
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
                        if any("voxlock" in item for item in candidate.origins)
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
                "speakers_extracted": len(candidates),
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
                "diarization_boundary_padding_seconds": (
                    cfg.diarization_boundary_padding_seconds
                    if self._diarizer is not None
                    else None
                ),
                "voiceprint_model": cfg.voiceprint_model,
            },
        )
        (output / "timeline.json").write_text(
            json.dumps(project.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return project
