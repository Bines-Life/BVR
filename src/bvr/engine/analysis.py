"""语音区域分析与整段上下文嵌入的选择逻辑喵。"""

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
    """分析相关能力：上下文嵌入、语音门控和质量评估都在这堆起来喵。"""

    def _embed_context(self, samples: np.ndarray) -> np.ndarray:
        """先做电平归一化再提取整段 embedding，返回 L2 归一化后的向量喵。"""
        normalized = normalize_level(
            samples,
            target_rms_dbfs=self.config.target_rms_dbfs,
            peak_ceiling_dbfs=self.config.peak_ceiling_dbfs,
        )
        return self._embedder.embed(normalized, self.config.sample_rate)

    def _full_context_embedding(
        self, raw: np.ndarray, selected: np.ndarray, regions: list[RegionReport]
    ) -> np.ndarray:
        """给选中的音频算整段嵌入；条件允许时再混入原声嵌入做平均喵。"""
        embedding = self._embed_context(selected)
        # 选中音频就是原声时，已经拿到最终结果，不用再算一遍。
        if selected is raw:
            return embedding
        # 强制增强可能丢掉说话人线索，所以只有每个原声区域都单独通过人声/噪声
        # 门控时，才考虑把原声视角也纳入。
        cfg = self.config
        if all(
            region.accepted
            and region.raw_speech_probability >= cfg.speech_probability_threshold
            and region.interference_probability <= cfg.high_interference_threshold
            for region in regions
        ):
            raw_embedding = self._embed_context(raw)
            similarity = float(np.dot(embedding, raw_embedding))
            # 只有原声嵌入和增强嵌入足够相似才等权平均，差太远说明增强改变了说话人表征。
            if similarity >= SPEAKER_MODEL_MATCH_THRESHOLDS[cfg.embedding_model]:
                return weighted_aggregate([embedding, raw_embedding], [1.0, 1.0])
        return embedding

    def _analyze_internal(self, source: AudioInput) -> _AnalysisInternal:
        """完整的音频分析流程：基础质量门控、逐区域变体选择、窗口嵌入与整体嵌入聚合喵。"""
        audio: AudioData = load_audio(source, target_rate=self.config.sample_rate)
        cfg = self.config
        raw_segments = self._segmenter.segments(audio.samples, cfg.sample_rate)
        basic_reasons: list[str] = []
        # 整段音频级别的硬性门控：太短、太长、太安静、削波，任一命中就整体判低质。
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
        # `context_samples` 在未降噪时直接指向原样本；一旦要写回增强片段才复制一份。
        context_samples = audio.samples

        if not basic_reasons:
            for index, vad_segment in enumerate(raw_segments):
                # VAD 边界可能越界，裁剪到合法样本区间再切片。
                start = max(0, vad_segment.start_sample)
                end = min(len(audio.samples), vad_segment.end_sample)
                raw_audio = audio.samples[start:end].copy()
                start_seconds = start / cfg.sample_rate
                end_seconds = end / cfg.sample_rate
                raw_semantic = self._semantic_assessment(raw_audio)
                raw_speech = raw_semantic.speech_probability
                raw_interference = raw_semantic.interference_probability

                # 区域本身太短（低于 `min_speech_ms`）直接拒掉，不值得提嵌入。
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
                # 变体选择返回 None：区分“压根不像人声”和“像但被噪声淹没”。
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
                # 降噪器可能改变尾部长短；全上下文模式下把片段裁回原来的采样数，保持时间对齐。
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
                # 处理后再跑一次 VAD，只把确实还是人声的时长计入有效语音。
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

                # 逐个人声子段提取固定窗口嵌入，再把窗口时间换算成整段音频的绝对时间。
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
                # 一个窗口都没抽出来时只记拒绝原因，不生成区域报告（保持原有行为）。
                if not region_windows:
                    rejected_reasons.append("no_embedding_windows")
                    continue

                # 把降噪片段按原时间位置写回整段副本，供后续整段上下文嵌入使用。
                if (
                    denoised
                    and cfg.use_full_context_embedding
                    and not cfg.legacy_raw_context
                    and audio.duration_seconds <= cfg.full_context_max_seconds
                ):
                    # 保留停顿和原始时间基准。有些增强器尾部返回的采样数会略有不同。
                    if context_samples is audio.samples:
                        context_samples = audio.samples.copy()
                    size = min(end - start, len(chosen_audio))
                    # 增强器是对每个区域独立归一化的，所以在全局归一化之前，
                    # 先按原区域的 RMS 电平把增强片段的音量还原回去。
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
                # 0.35 是“疑似合成语音”的告警阈值，原声或降噪结果任一达到就记一条。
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

        # 语音占比用通过区域的累计有效时长除以整段时长；零时长直接记 0。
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

        # 最终状态判定严格按优先级：基础门控 > 无语音段 > 无可用窗口 > 有效时长不足 > 一致性。
        if basic_reasons:
            status = AnalysisStatus.LOW_QUALITY
            analysis_reason = basic_reasons[0]
            quality_score = 0.0
        elif not raw_segments:
            status = AnalysisStatus.NO_SPEECH
            analysis_reason = "voice_activity_not_detected"
            quality_score = 0.0
        elif not all_windows:
            # 所有被拒区域都只是因为不像人声/被噪声淹没时，归为 NO_SPEECH 而非低质。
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
            # 开了严格一致性检查且窗口够多时，低于阈值就拒绝，防止一段音频里混了多个人。
            if (
                cfg.reject_inconsistent_input
                and len(all_windows) >= 2
                and consistency < cfg.min_input_consistency
            ):
                status = AnalysisStatus.LOW_QUALITY
                analysis_reason = "inconsistent_speaker_windows"
                quality_score = 0.0
            else:
                # 窗口权重 = 窗口自身权重 × 所属区域质量分，低质量区域自然被压下去。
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
                        # 只在全原声情况下测语音电平动态，用来判断是否存在持续底噪。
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
        """分析音频并返回人声/噪声分类与质量报告，不做声纹匹配喵。"""
        return self._analyze_internal(source).report
