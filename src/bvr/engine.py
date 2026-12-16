"""End-to-end local voiceprint analysis, enrollment, identification, and verification."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np

from .audio import (
    AudioData,
    AudioInput,
    load_audio,
    normalize_level,
    peak_dbfs,
    rms_dbfs,
)
from .calibration import compute_calibration
from .config import DenoiseMode, EngineConfig
from .embedding import (
    CamPlusEmbedder,
    EmbeddingWindow,
    extract_windows,
    l2_normalize,
    mean_pairwise_cosine,
    weighted_aggregate,
)
from .enhance import GtcrnDenoiser
from .errors import EnrollmentError
from .gallery import Gallery
from .models import ModelPaths, default_data_dir, default_models_dir, ensure_models
from .semantic import SemanticAssessor
from .types import (
    AnalysisReport,
    AnalysisStatus,
    CalibrationReport,
    Candidate,
    EnrollmentResult,
    IdentificationResult,
    QualityReport,
    RecognitionStatus,
    RegionMatch,
    RegionReport,
    SemanticAssessment,
    VerificationResult,
    VerificationStatus,
)
from .vad import SileroSegmenter, SpeechSegment


@dataclass(frozen=True)
class _WindowInternal:
    start_seconds: float
    end_seconds: float
    embedding: np.ndarray
    weight: float


@dataclass(frozen=True)
class _RegionInternal:
    report: RegionReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]


@dataclass(frozen=True)
class _AnalysisInternal:
    report: AnalysisReport
    embedding: np.ndarray | None
    windows: tuple[_WindowInternal, ...]
    regions: tuple[_RegionInternal, ...]
    consistency: float


def _clip_unit(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _estimate_snr_db(
    samples: np.ndarray,
    segments: Sequence[SpeechSegment],
    sample_rate: int,
) -> float | None:
    if not segments or len(samples) == 0:
        return None
    mask = np.zeros(len(samples), dtype=bool)
    for segment in segments:
        mask[max(0, segment.start_sample) : min(len(samples), segment.end_sample)] = (
            True
        )
    speech = samples[mask]
    noise = samples[~mask]
    if len(speech) == 0 or len(noise) == 0:
        return None
    speech_power = float(np.mean(np.square(speech, dtype=np.float64)))
    noise_power = float(np.mean(np.square(noise, dtype=np.float64)))
    if noise_power <= 1e-14:
        return 60.0
    signal_power = max(speech_power - noise_power, speech_power * 0.05, 1e-14)
    return float(np.clip(10.0 * np.log10(signal_power / noise_power), -20.0, 60.0))


def _region_quality(
    used_seconds: float,
    speech_probability: float,
    residual_interference: float,
    *,
    denoised: bool,
) -> float:
    duration_term = min(1.0, used_seconds / 2.0)
    score = (
        0.45 * _clip_unit(speech_probability)
        + 0.35 * (1.0 - _clip_unit(residual_interference))
        + 0.20 * duration_term
    )
    if denoised:
        score *= 0.95
    return _clip_unit(score)


class VoiceprintEngine:
    """Voice activity gating, noise filtering, speaker embeddings, and matching.

    The engine never performs speech-to-text. Raw audio is decoded in memory and
    is not stored in the gallery; only embeddings and quality metadata persist.
    """

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        models_dir: Path | str | None = None,
        gallery_path: Path | str | None = None,
    ):
        self.config = config or EngineConfig()
        if (
            self.config.denoise_mode is DenoiseMode.ALWAYS
            and not self.config.enable_denoiser
        ):
            raise ValueError("denoise_mode=always requires enable_denoiser=True")
        include_denoiser = self.config.enable_denoiser
        include_semantic = self.config.enable_semantic_filter
        self._models_dir = (
            Path(models_dir).expanduser() if models_dir else default_models_dir()
        )
        self.model_paths: ModelPaths = ensure_models(
            self._models_dir,
            include_denoiser=include_denoiser,
            include_semantic=include_semantic,
            include_eres2net=self.config.embedding_model == "eres2net_base",
            include_wespeaker_en=(
                self.config.embedding_model == "wespeaker_en_r34_lm"
            ),
            download=self.config.auto_download,
        )
        self._segmenter = SileroSegmenter(self.model_paths.silero_vad, self.config)
        self._semantic = (
            SemanticAssessor(
                self.model_paths.audio_tagger_model,
                self.model_paths.audio_tagger_labels,
                self.config,
            )
            if include_semantic
            and self.model_paths.audio_tagger_model
            and self.model_paths.audio_tagger_labels
            else None
        )
        self._denoiser = (
            GtcrnDenoiser(self.model_paths.gtcrn, self.config)
            if include_denoiser and self.model_paths.gtcrn is not None
            else None
        )
        embedder_path, self._speaker_model_id, self._speaker_model_sha256 = (
            self.model_paths.speaker_model(self.config.embedding_model)
        )
        self._embedder = CamPlusEmbedder(
            embedder_path,
            self.config,
            model_id=self._speaker_model_id,
        )
        self._gallery_path = (
            Path(gallery_path).expanduser()
            if gallery_path is not None
            else default_data_dir() / "voices.sqlite3"
        )
        self._gallery: Gallery | None = None
        self._gallery_lock = threading.RLock()

    @property
    def gallery(self) -> Gallery:
        with self._gallery_lock:
            if self._gallery is None:
                self._gallery = Gallery(
                    self._gallery_path,
                    model_id=self.embedding_recipe_id,
                    model_sha256=self._speaker_model_sha256,
                    embedding_dim=self._embedder.dim,
                )
            return self._gallery

    @property
    def embedding_recipe_id(self) -> str:
        """Fingerprint of model plus geometry/level settings that change embeddings."""
        return f"{self._speaker_model_id}{self.config.embedding_recipe_suffix}"

    @property
    def gallery_path(self) -> Path:
        return self._gallery_path

    def _semantic_assessment(self, samples: np.ndarray) -> SemanticAssessment:
        if self._semantic is None:
            return SemanticAssessment(
                speech_probability=1.0, interference_probability=0.0
            )
        return self._semantic.assess(samples, self.config.sample_rate)

    def _can_use_full_context_embedding(
        self,
        *,
        duration_seconds: float,
        raw_region_count: int,
        regions: Sequence[_RegionInternal],
        speech_ratio: float,
    ) -> bool:
        """Return whether one natural recording-level embedding is safe to use.

        VAD and semantic checks remain authoritative for eligibility. When the
        recording is speech-dominated and the input is not too long, embedding
        the normalized recording once preserves natural pauses and phonetic
        context. Rejected VAD regions are allowed only within the configured
        span ratio and per-region limits; this prevents a brief reverberation
        tail artifact from blocking full-context extraction. Otherwise we keep
        the gated window embedding so isolated speech inside a long noisy
        recording cannot be diluted by unrelated background audio.
        """
        cfg = self.config
        rejected_ratio, rejected_seconds = cfg.full_context_rejection_limits
        accepted_regions = [
            region for region in regions if region.report.accepted
        ]
        if not accepted_regions:
            return False
        rejected_durations = [
            max(0.0, region.report.end_seconds - region.report.start_seconds)
            for region in regions
            if not region.report.accepted
        ]
        candidate_duration = sum(
            max(0.0, region.report.end_seconds - region.report.start_seconds)
            for region in regions
        )
        rejected_duration = sum(rejected_durations)
        rejection_within_ratio = (
            rejected_duration <= rejected_ratio * candidate_duration + 1e-9
        )
        rejection_within_region_limit = all(
            duration <= rejected_seconds + 1e-9 for duration in rejected_durations
        )
        return (
            cfg.use_full_context_embedding
            and raw_region_count > 0
            and len(regions) == raw_region_count
            and rejection_within_ratio
            and rejection_within_region_limit
            and duration_seconds <= cfg.full_context_max_seconds
            and speech_ratio >= cfg.min_full_context_speech_ratio
        )

    def _select_variant(
        self,
        raw_audio: np.ndarray,
        raw_semantic: SemanticAssessment,
    ) -> (
        tuple[np.ndarray, bool, SemanticAssessment, tuple[str, ...], tuple[str, ...]]
        | None
    ):
        cfg = self.config
        raw_speech = raw_semantic.speech_probability
        raw_interference = raw_semantic.interference_probability
        has_semantic = self._semantic is not None

        # VAD alone can fire on singing, whistles, or animals. Never let the
        # enhancer invent speech that had no speech evidence in the raw signal.
        if has_semantic and raw_speech < cfg.min_raw_speech_evidence:
            return None

        raw_ok = (not has_semantic) or (
            raw_speech >= cfg.speech_probability_threshold
            and raw_interference <= cfg.high_interference_threshold
        )
        if cfg.denoise_mode is DenoiseMode.OFF or self._denoiser is None:
            if raw_ok:
                return raw_audio, False, raw_semantic, (), ()
            return None
        if cfg.denoise_mode is DenoiseMode.AUTO and raw_ok:
            return raw_audio, False, raw_semantic, (), ()

        base = normalize_level(
            raw_audio,
            target_rms_dbfs=cfg.target_rms_dbfs,
            peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
        )
        enhanced = normalize_level(
            self._denoiser.denoise(base, cfg.sample_rate),
            target_rms_dbfs=cfg.target_rms_dbfs,
            peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
        )
        final_semantic = self._semantic_assessment(enhanced)
        final_speech = final_semantic.speech_probability
        final_interference = final_semantic.interference_probability
        required_speech = (
            max(0.55, cfg.speech_probability_threshold)
            if has_semantic and raw_speech < cfg.speech_probability_threshold
            else cfg.speech_probability_threshold
        )
        enhanced_ok = not has_semantic or (
            final_speech >= required_speech
            and final_interference <= cfg.residual_interference_threshold
            and final_speech >= raw_speech - 0.10
        )
        if enhanced_ok:
            enhanced_warnings = ["denoised_for_embedding"]
            if (
                max(
                    raw_semantic.synthetic_probability,
                    final_semantic.synthetic_probability,
                )
                >= 0.35
            ):
                enhanced_warnings.append("possible_synthetic_speech")
            return enhanced, True, final_semantic, (), tuple(enhanced_warnings)

        if raw_ok:
            return raw_audio, False, raw_semantic, (), ("denoise_rejected_kept_raw",)
        if has_semantic and raw_speech >= 0.65 and raw_interference <= 0.85:
            return raw_audio, False, raw_semantic, (), ("high_interference_kept_raw",)
        return None

    def _analyze_internal(self, source: AudioInput) -> _AnalysisInternal:
        audio: AudioData = load_audio(source, target_rate=self.config.sample_rate)
        cfg = self.config
        raw_segments = self._segmenter.segments(audio.samples, cfg.sample_rate)
        basic_reasons: list[str] = []
        if audio.duration_seconds < cfg.min_audio_seconds:
            basic_reasons.append("too_short")
        if audio.duration_seconds > cfg.max_audio_seconds:
            basic_reasons.append("too_long")
        peak = peak_dbfs(audio.samples)
        level = rms_dbfs(audio.samples)
        if peak is None or peak < cfg.min_peak_dbfs:
            basic_reasons.append("too_quiet")
        if audio.clipping_ratio > cfg.max_clipping_ratio:
            basic_reasons.append("clipped")

        region_reports: list[RegionReport] = []
        region_internals: list[_RegionInternal] = []
        all_windows: list[_WindowInternal] = []
        warnings: list[str] = []
        rejected_reasons: list[str] = []
        accepted_seconds = 0.0

        if not basic_reasons:
            for index, vad_segment in enumerate(raw_segments):
                start = max(0, vad_segment.start_sample)
                end = min(len(audio.samples), vad_segment.end_sample)
                raw_audio = audio.samples[start:end].copy()
                start_seconds = start / cfg.sample_rate
                end_seconds = end / cfg.sample_rate
                raw_semantic = self._semantic_assessment(raw_audio)
                raw_speech = raw_semantic.speech_probability
                raw_interference = raw_semantic.interference_probability

                if len(raw_audio) / cfg.sample_rate < cfg.min_speech_ms / 1000.0:
                    region_reasons = ("region_too_short",)
                    rejected_reasons.extend(region_reasons)
                    region_reports.append(
                        RegionReport(
                            index=index,
                            start_seconds=start_seconds,
                            end_seconds=end_seconds,
                            accepted=False,
                            denoised=False,
                            quality_score=0.0,
                            raw_speech_probability=raw_speech,
                            final_speech_probability=raw_speech,
                            interference_probability=raw_interference,
                            residual_interference_probability=raw_interference,
                            reasons=region_reasons,
                        )
                    )
                    region_internals.append(
                        _RegionInternal(
                            report=region_reports[-1], embedding=None, windows=()
                        )
                    )
                    continue

                selection = self._select_variant(raw_audio, raw_semantic)
                if selection is None:
                    rejection_reason = (
                        "non_speech_audio"
                        if self._semantic is not None
                        and raw_semantic.speech_probability
                        < cfg.min_raw_speech_evidence
                        else "noise_dominated"
                    )
                    rejected_reasons.append(rejection_reason)
                    region_reports.append(
                        RegionReport(
                            index=index,
                            start_seconds=start_seconds,
                            end_seconds=end_seconds,
                            accepted=False,
                            denoised=False,
                            quality_score=0.0,
                            raw_speech_probability=raw_speech,
                            final_speech_probability=raw_speech,
                            interference_probability=raw_interference,
                            residual_interference_probability=raw_interference,
                            reasons=(rejection_reason,),
                        )
                    )
                    region_internals.append(
                        _RegionInternal(
                            report=region_reports[-1], embedding=None, windows=()
                        )
                    )
                    continue

                (
                    chosen_audio,
                    denoised,
                    final_semantic,
                    selection_reasons,
                    region_warnings,
                ) = selection
                normalized = normalize_level(
                    chosen_audio,
                    target_rms_dbfs=cfg.target_rms_dbfs,
                    peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
                )
                final_segments = self._segmenter.segments(normalized, cfg.sample_rate)
                used_seconds = (
                    sum(
                        max(0, segment.end_sample - segment.start_sample)
                        for segment in final_segments
                    )
                    / cfg.sample_rate
                )
                if used_seconds < cfg.min_speech_ms / 1000.0:
                    selection_reasons = ("voice_lost_after_processing",)
                    rejected_reasons.extend(selection_reasons)
                    region_reports.append(
                        RegionReport(
                            index=index,
                            start_seconds=start_seconds,
                            end_seconds=end_seconds,
                            accepted=False,
                            denoised=denoised,
                            quality_score=0.0,
                            raw_speech_probability=raw_speech,
                            final_speech_probability=final_semantic.speech_probability,
                            interference_probability=raw_interference,
                            residual_interference_probability=final_semantic.interference_probability,
                            reasons=selection_reasons,
                            warnings=region_warnings,
                        )
                    )
                    region_internals.append(
                        _RegionInternal(
                            report=region_reports[-1], embedding=None, windows=()
                        )
                    )
                    continue

                region_windows: list[_WindowInternal] = []
                for speech_segment in final_segments:
                    sub_audio = normalized[
                        speech_segment.start_sample : speech_segment.end_sample
                    ]
                    extracted: list[EmbeddingWindow] = extract_windows(
                        self._embedder, sub_audio, cfg
                    )
                    for window in extracted:
                        absolute_start = (
                            start + speech_segment.start_sample + window.start_sample
                        ) / cfg.sample_rate
                        absolute_end = (
                            start + speech_segment.start_sample + window.end_sample
                        ) / cfg.sample_rate
                        region_windows.append(
                            _WindowInternal(
                                start_seconds=absolute_start,
                                end_seconds=absolute_end,
                                embedding=window.embedding,
                                weight=window.weight,
                            )
                        )
                if not region_windows:
                    rejected_reasons.append("no_embedding_windows")
                    continue

                quality_score = _region_quality(
                    used_seconds,
                    final_semantic.speech_probability,
                    final_semantic.interference_probability,
                    denoised=denoised,
                )
                region_embedding = weighted_aggregate(
                    [window.embedding for window in region_windows],
                    [window.weight for window in region_windows],
                )
                final_warnings = list(region_warnings)
                if (
                    max(
                        raw_semantic.synthetic_probability,
                        final_semantic.synthetic_probability,
                    )
                    >= 0.35
                    and "possible_synthetic_speech" not in final_warnings
                ):
                    final_warnings.append("possible_synthetic_speech")
                region_report = RegionReport(
                    index=index,
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    accepted=True,
                    denoised=denoised,
                    quality_score=quality_score,
                    raw_speech_probability=raw_speech,
                    final_speech_probability=final_semantic.speech_probability,
                    interference_probability=raw_interference,
                    residual_interference_probability=final_semantic.interference_probability,
                    reasons=selection_reasons,
                    warnings=tuple(final_warnings),
                )
                region_reports.append(region_report)
                region_internals.append(
                    _RegionInternal(
                        report=region_report,
                        embedding=region_embedding,
                        windows=tuple(region_windows),
                    )
                )
                all_windows.extend(region_windows)
                accepted_seconds += used_seconds
                for warning in final_warnings:
                    if warning not in warnings:
                        warnings.append(warning)

        speech_ratio = (
            accepted_seconds / audio.duration_seconds
            if audio.duration_seconds > 0
            else 0.0
        )
        estimated_snr = _estimate_snr_db(audio.samples, raw_segments, cfg.sample_rate)
        quality_warnings = tuple(warnings)
        status: AnalysisStatus
        analysis_reason: str
        embedding: np.ndarray | None = None
        consistency = 1.0

        if basic_reasons:
            status = AnalysisStatus.LOW_QUALITY
            analysis_reason = basic_reasons[0]
            quality_score = 0.0
        elif not raw_segments:
            status = AnalysisStatus.NO_SPEECH
            analysis_reason = "voice_activity_not_detected"
            quality_score = 0.0
        elif not all_windows:
            non_speech_only = rejected_reasons and all(
                item in {"non_speech_audio", "noise_dominated"}
                for item in rejected_reasons
            )
            status = (
                AnalysisStatus.NO_SPEECH
                if non_speech_only
                else AnalysisStatus.LOW_QUALITY
            )
            analysis_reason = (
                "no_human_speech_detected"
                if non_speech_only
                else "no_usable_speech_regions"
            )
            quality_score = 0.0
        elif accepted_seconds < cfg.min_speech_seconds:
            status = AnalysisStatus.LOW_QUALITY
            analysis_reason = "insufficient_speech"
            quality_score = 0.0
        else:
            embeddings = [window.embedding for window in all_windows]
            consistency = mean_pairwise_cosine(embeddings)
            if (
                cfg.reject_inconsistent_input
                and len(all_windows) >= 2
                and consistency < cfg.min_input_consistency
            ):
                status = AnalysisStatus.LOW_QUALITY
                analysis_reason = "inconsistent_speaker_windows"
                quality_score = 0.0
            else:
                weights: list[float] = []
                for region in region_internals:
                    if region.report.accepted:
                        weights.extend(
                            window.weight * region.report.quality_score
                            for window in region.windows
                        )
                if self._can_use_full_context_embedding(
                    duration_seconds=audio.duration_seconds,
                    raw_region_count=len(raw_segments),
                    regions=region_internals,
                    speech_ratio=speech_ratio,
                ):
                    full_context_audio = normalize_level(
                        audio.samples,
                        target_rms_dbfs=cfg.target_rms_dbfs,
                        peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
                    )
                    embedding = self._embedder.embed(
                        full_context_audio, cfg.sample_rate
                    )
                else:
                    embedding = weighted_aggregate(embeddings, weights)
                total_quality_weight = sum(
                    region.report.quality_score
                    * max(0.0, region.report.end_seconds - region.report.start_seconds)
                    for region in region_internals
                    if region.report.accepted
                )
                accepted_region_duration = sum(
                    max(0.0, region.report.end_seconds - region.report.start_seconds)
                    for region in region_internals
                    if region.report.accepted
                )
                quality_score = (
                    total_quality_weight / accepted_region_duration
                    if accepted_region_duration > 0
                    else 0.0
                )
                status = AnalysisStatus.READY
                analysis_reason = "speech_ready"

        quality = QualityReport(
            accepted=status is AnalysisStatus.READY,
            score=_clip_unit(quality_score),
            peak_dbfs=peak,
            rms_dbfs=level,
            clipping_ratio=audio.clipping_ratio,
            estimated_snr_db=estimated_snr,
            reasons=(analysis_reason,) if status is not AnalysisStatus.READY else (),
            warnings=quality_warnings,
        )
        analysis_report = AnalysisReport(
            status=status,
            reason=analysis_reason,
            duration_seconds=audio.duration_seconds,
            speech_seconds=accepted_seconds,
            speech_ratio=_clip_unit(speech_ratio),
            quality=quality,
            regions=tuple(region_reports),
            model_id=self._embedder.model_id,
            warnings=quality_warnings,
        )
        return _AnalysisInternal(
            report=analysis_report,
            embedding=embedding,
            windows=tuple(all_windows),
            regions=tuple(region_internals),
            consistency=consistency,
        )

    def analyze(self, source: AudioInput) -> AnalysisReport:
        """Analyze audio and report speech/noise classification without matching."""
        return self._analyze_internal(source).report

    def enroll(
        self,
        speaker_id: str,
        sources: Sequence[AudioInput] | AudioInput,
        *,
        replace: bool = False,
        display_name: str | None = None,
        threshold: float | None = None,
        metadata: dict | None = None,
    ) -> EnrollmentResult:
        is_rate_tuple = (
            isinstance(sources, tuple)
            and len(sources) == 2
            and isinstance(sources[0], np.ndarray)
            and isinstance(sources[1], int)
        )
        if is_rate_tuple:
            samples: list[AudioInput] = [cast(AudioInput, sources)]
        elif isinstance(sources, (list, tuple)):
            samples = [cast(AudioInput, item) for item in sources]
        else:
            samples = [cast(AudioInput, sources)]
        if not samples:
            raise EnrollmentError("注册至少需要一段音频")
        all_windows: list[_WindowInternal] = []
        sample_rows: list[dict] = []
        total_seconds = 0.0
        weighted_quality = 0.0
        warnings: list[str] = []
        analyzed = 0
        for index, source in enumerate(samples):
            internal = self._analyze_internal(source)
            if (
                internal.report.status is not AnalysisStatus.READY
                or internal.embedding is None
            ):
                warnings.append(f"skipped_sample_{index + 1}:{internal.report.reason}")
                continue
            analyzed += 1
            all_windows.extend(internal.windows)
            seconds = internal.report.speech_seconds
            total_seconds += seconds
            weighted_quality += internal.report.quality.score * seconds
            sample_rows.append(
                {
                    "embedding": internal.embedding,
                    "duration_seconds": seconds,
                    "quality_score": internal.report.quality.score,
                }
            )
        if not all_windows or analyzed == 0:
            raise EnrollmentError("没有可用于注册的清晰人声样本")
        if total_seconds < self.config.min_enrollment_seconds:
            raise EnrollmentError(
                f"有效人声共 {total_seconds:.2f} 秒，至少需要 {self.config.min_enrollment_seconds:.2f} 秒"
            )
        embeddings = [window.embedding for window in all_windows]
        consistency = mean_pairwise_cosine(embeddings)
        if consistency < self.config.min_enrollment_consistency:
            raise EnrollmentError(
                f"注册片段的一致性过低（{consistency:.3f}），可能混入其他说话人或强噪声"
            )
        if consistency < self.config.warn_enrollment_consistency:
            warnings.append("low_enrollment_consistency")
        if analyzed == 1 and total_seconds < 6.0:
            warnings.append("enroll_multiple_samples_for_better_robustness")

        if self.config.use_full_context_embedding:
            sample_embeddings = [row["embedding"] for row in sample_rows]
            sample_weights = [
                max(1e-6, row["duration_seconds"] * row["quality_score"])
                for row in sample_rows
            ]
            prototype = weighted_aggregate(sample_embeddings, sample_weights)
        else:
            weights = [window.weight for window in all_windows]
            prototype = weighted_aggregate(embeddings, weights)
        quality_score = weighted_quality / total_seconds if total_seconds > 0 else 0.0
        profile_metadata = {
            **(metadata or {}),
            "consistency": round(consistency, 6),
            "embedding_window_seconds": self.config.embedding_window_seconds,
            "embedding_aggregation": (
                "full_context_v1"
                if self.config.use_full_context_embedding
                else "gated_windows_v1"
            ),
            "enrollment_version": 2 if self.config.use_full_context_embedding else 1,
        }
        replaced = self.gallery.upsert_profile(
            speaker_id,
            prototype,
            display_name=display_name,
            threshold=threshold,
            metadata=profile_metadata,
            enrollments=sample_rows,
            replace=replace,
        )
        return EnrollmentResult(
            profile_id=speaker_id,
            display_name=display_name or speaker_id,
            accepted_seconds=total_seconds,
            sample_count=analyzed,
            quality_score=_clip_unit(quality_score),
            consistency=consistency,
            replaced=replaced,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _region_matches(self, internal: _AnalysisInternal) -> tuple[RegionMatch, ...]:
        rows: list[RegionMatch] = []
        for region in internal.regions:
            if not region.report.accepted or region.embedding is None:
                continue
            matches = self.gallery.search(region.embedding, top_k=1)
            if not matches:
                rows.append(
                    RegionMatch(
                        index=region.report.index,
                        start_seconds=region.report.start_seconds,
                        end_seconds=region.report.end_seconds,
                        speaker_id=None,
                        display_name=None,
                        score=None,
                    )
                )
                continue
            top = matches[0]
            threshold = (
                top["threshold"]
                if top["threshold"] is not None
                else self.config.match_threshold
            )
            accepted = top["score"] >= threshold
            rows.append(
                RegionMatch(
                    index=region.report.index,
                    start_seconds=region.report.start_seconds,
                    end_seconds=region.report.end_seconds,
                    speaker_id=top["speaker_id"] if accepted else None,
                    display_name=top["display_name"] if accepted else None,
                    score=float(top["score"]),
                )
            )
        return tuple(rows)

    def identify(
        self,
        source: AudioInput,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> IdentificationResult:
        internal = self._analyze_internal(source)
        report = internal.report
        requested_top_k = self.config.top_k if top_k is None else max(1, int(top_k))
        default_threshold = (
            self.config.match_threshold if threshold is None else float(threshold)
        )
        if report.status is AnalysisStatus.NO_SPEECH:
            return IdentificationResult(
                status=RecognitionStatus.NO_SPEECH,
                reason=report.reason,
                speaker_id=None,
                display_name=None,
                score=None,
                threshold=default_threshold,
                margin=None,
                candidates=(),
                region_matches=(),
                analysis=report,
            )
        if report.status is AnalysisStatus.LOW_QUALITY or internal.embedding is None:
            return IdentificationResult(
                status=RecognitionStatus.LOW_QUALITY,
                reason=report.reason,
                speaker_id=None,
                display_name=None,
                score=None,
                threshold=default_threshold,
                margin=None,
                candidates=(),
                region_matches=(),
                analysis=report,
            )

        ranked = self.gallery.search(internal.embedding, top_k=max(requested_top_k, 2))
        candidates = []
        for index, row in enumerate(ranked[:requested_top_k]):
            next_score = ranked[index + 1]["score"] if index + 1 < len(ranked) else None
            margin = None if next_score is None else max(0.0, row["score"] - next_score)
            candidates.append(
                Candidate(
                    speaker_id=row["speaker_id"],
                    display_name=row["display_name"],
                    score=float(row["score"]),
                    margin=margin,
                )
            )
        region_matches = self._region_matches(internal)
        if (
            len(internal.windows) >= 2
            and internal.consistency < self.config.min_input_consistency
        ):
            return IdentificationResult(
                status=RecognitionStatus.AMBIGUOUS,
                reason="inconsistent_speaker_windows",
                speaker_id=None,
                display_name=None,
                score=candidates[0].score if candidates else None,
                threshold=default_threshold,
                margin=candidates[0].margin if candidates else None,
                candidates=tuple(candidates),
                region_matches=region_matches,
                analysis=report,
            )
        if not ranked:
            return IdentificationResult(
                status=RecognitionStatus.UNKNOWN,
                reason="gallery_empty",
                speaker_id=None,
                display_name=None,
                score=None,
                threshold=default_threshold,
                margin=None,
                candidates=(),
                region_matches=region_matches,
                analysis=report,
            )
        top = ranked[0]
        effective_threshold = (
            float(threshold)
            if threshold is not None
            else float(top["threshold"])
            if top["threshold"] is not None
            else self.config.match_threshold
        )
        top_margin = (
            float(top["score"] - ranked[1]["score"]) if len(ranked) >= 2 else None
        )
        matched_ids = {
            row.speaker_id for row in region_matches if row.speaker_id is not None
        }
        if len(matched_ids) > 1:
            return IdentificationResult(
                status=RecognitionStatus.MULTIPLE_SPEAKERS,
                reason="different_profiles_matched_in_different_regions",
                speaker_id=None,
                display_name=None,
                score=float(top["score"]),
                threshold=effective_threshold,
                margin=top_margin,
                candidates=tuple(candidates),
                region_matches=region_matches,
                analysis=report,
            )
        if float(top["score"]) < effective_threshold:
            return IdentificationResult(
                status=RecognitionStatus.UNKNOWN,
                reason="below_threshold",
                speaker_id=None,
                display_name=None,
                score=float(top["score"]),
                threshold=effective_threshold,
                margin=top_margin,
                candidates=tuple(candidates),
                region_matches=region_matches,
                analysis=report,
            )
        if top_margin is not None and top_margin < self.config.match_margin:
            return IdentificationResult(
                status=RecognitionStatus.AMBIGUOUS,
                reason="candidate_margin_too_small",
                speaker_id=None,
                display_name=None,
                score=float(top["score"]),
                threshold=effective_threshold,
                margin=top_margin,
                candidates=tuple(candidates),
                region_matches=region_matches,
                analysis=report,
            )
        return IdentificationResult(
            status=RecognitionStatus.IDENTIFIED,
            reason="matched",
            speaker_id=top["speaker_id"],
            display_name=top["display_name"],
            score=float(top["score"]),
            threshold=effective_threshold,
            margin=top_margin,
            candidates=tuple(candidates),
            region_matches=region_matches,
            analysis=report,
        )

    def verify(
        self,
        speaker_id: str,
        source: AudioInput,
        *,
        threshold: float | None = None,
    ) -> VerificationResult:
        profile = self.gallery.get_profile(speaker_id)
        effective_threshold = (
            float(threshold)
            if threshold is not None
            else float(profile["threshold"])
            if profile["threshold"] is not None
            else self.config.match_threshold
        )
        internal = self._analyze_internal(source)
        report = internal.report
        if report.status is AnalysisStatus.NO_SPEECH or internal.embedding is None:
            return VerificationResult(
                status=VerificationStatus.NO_SPEECH,
                verified=False,
                reason=report.reason,
                speaker_id=speaker_id,
                display_name=profile["display_name"],
                score=None,
                threshold=effective_threshold,
                analysis=report,
            )
        if report.status is AnalysisStatus.LOW_QUALITY:
            return VerificationResult(
                status=VerificationStatus.LOW_QUALITY,
                verified=False,
                reason=report.reason,
                speaker_id=speaker_id,
                display_name=profile["display_name"],
                score=None,
                threshold=effective_threshold,
                analysis=report,
            )
        score = float(
            np.dot(l2_normalize(internal.embedding), l2_normalize(profile["embedding"]))
        )
        accepted = score >= effective_threshold
        return VerificationResult(
            status=VerificationStatus.MATCH
            if accepted
            else VerificationStatus.NO_MATCH,
            verified=accepted,
            reason="score_at_or_above_threshold"
            if accepted
            else "score_below_threshold",
            speaker_id=speaker_id,
            display_name=profile["display_name"],
            score=score,
            threshold=effective_threshold,
            analysis=report,
        )

    def pair_similarity(self, left: AudioInput, right: AudioInput) -> float:
        first = self._analyze_internal(left)
        second = self._analyze_internal(right)
        if first.report.status is not AnalysisStatus.READY or first.embedding is None:
            raise EnrollmentError(f"第一段音频不可用于比较：{first.report.reason}")
        if second.report.status is not AnalysisStatus.READY or second.embedding is None:
            raise EnrollmentError(f"第二段音频不可用于比较：{second.report.reason}")
        return float(
            np.dot(l2_normalize(first.embedding), l2_normalize(second.embedding))
        )

    def calibrate(
        self,
        pairs: Iterable[tuple[AudioInput, AudioInput, bool]],
        *,
        target_far: float = 0.01,
    ) -> CalibrationReport:
        scores: list[float] = []
        labels: list[bool] = []
        for left, right, same_speaker in pairs:
            scores.append(self.pair_similarity(left, right))
            labels.append(bool(same_speaker))
        return compute_calibration(scores, labels, target_far=target_far)
