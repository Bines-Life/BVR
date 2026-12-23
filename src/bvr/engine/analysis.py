"""Speech-region analysis and full-context embedding selection."""

from __future__ import annotations

import numpy as np

from ..audio import (
    AudioData,
    AudioInput,
    load_audio,
    normalize_level,
    peak_dbfs,
    rms_dbfs,
)
from ..config import SPEAKER_MODEL_MATCH_THRESHOLDS
from ..embedding import (
    EmbeddingWindow,
    extract_windows,
    mean_pairwise_cosine,
    weighted_aggregate,
)
from ..types import (
    AnalysisReport,
    AnalysisStatus,
    QualityReport,
    RegionReport,
)
from .state import _EngineState
from .types import (
    _AnalysisInternal,
    _clip_unit,
    _estimate_snr_db,
    _region_quality,
    _RegionInternal,
    _speech_level_range_db,
    _WindowInternal,
)


class _EngineAnalysisMixin(_EngineState):
    def _embed_context(self, samples: np.ndarray) -> np.ndarray:
        normalized = normalize_level(
            samples,
            target_rms_dbfs=self.config.target_rms_dbfs,
            peak_ceiling_dbfs=self.config.peak_ceiling_dbfs,
        )
        return self._embedder.embed(normalized, self.config.sample_rate)

    def _full_context_embedding(
        self, raw: np.ndarray, selected: np.ndarray, regions: list[RegionReport]
    ) -> np.ndarray:
        embedding = self._embed_context(selected)
        if selected is raw:
            return embedding
        # Forced enhancement can discard speaker cues. Only consider the raw
        # view if every raw region independently passed the speech/noise gate.
        cfg = self.config
        if all(
            region.accepted
            and region.raw_speech_probability >= cfg.speech_probability_threshold
            and region.interference_probability <= cfg.high_interference_threshold
            for region in regions
        ):
            raw_embedding = self._embed_context(raw)
            similarity = float(np.dot(embedding, raw_embedding))
            if similarity >= SPEAKER_MODEL_MATCH_THRESHOLDS[cfg.embedding_model]:
                return weighted_aggregate([embedding, raw_embedding], [1.0, 1.0])
        return embedding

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
        context_samples = audio.samples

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
                if (
                    denoised
                    and cfg.use_full_context_embedding
                    and not cfg.legacy_raw_context
                ):
                    chosen_audio = chosen_audio[: end - start]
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

                if (
                    denoised
                    and cfg.use_full_context_embedding
                    and not cfg.legacy_raw_context
                    and audio.duration_seconds <= cfg.full_context_max_seconds
                ):
                    # Preserve pauses and the original time base. Some enhancers
                    # return a slightly different number of samples at the tail.
                    if context_samples is audio.samples:
                        context_samples = audio.samples.copy()
                    size = min(end - start, len(chosen_audio))
                    # The enhancer normalizes each region independently. Restore
                    # its level relative to raw regions before global normalization.
                    raw_level = rms_dbfs(raw_audio)
                    context_samples[start : start + size] = normalize_level(
                        chosen_audio[:size],
                        target_rms_dbfs=raw_level
                        if raw_level is not None
                        else cfg.target_rms_dbfs,
                        peak_ceiling_dbfs=0.0,
                    )
                    context_samples[start + size : end] = 0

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
        level_range_db = None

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
                    embedding = self._full_context_embedding(
                        audio.samples, context_samples, region_reports
                    )
                    if self._semantic is not None and all(
                        r.accepted and not r.denoised for r in region_reports
                    ):
                        level_range_db = _speech_level_range_db(
                            audio.samples, raw_segments, cfg.sample_rate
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
            full_context_level_range_db=level_range_db,
        )

    def analyze(self, source: AudioInput) -> AnalysisReport:
        """Analyze audio and report speech/noise classification without matching."""
        return self._analyze_internal(source).report
