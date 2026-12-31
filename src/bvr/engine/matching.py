"""开放集辨认、验证、成对相似度与阈值校准的实现喵。"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..audio import AudioInput
from ..calibration import TrialLabel, _same_speaker, _target_far, compute_calibration
from ..config import SPEAKER_MODEL_MATCH_THRESHOLDS
from ..embedding import l2_normalize
from ..errors import EnrollmentError
from ..gallery import GalleryDecision, GallerySearchSnapshot, decide_match, match_cutoff
from ..types import (
    AnalysisStatus,
    CalibrationReport,
    Candidate,
    IdentificationResult,
    RecognitionStatus,
    RegionMatch,
    VerificationResult,
    VerificationStatus,
)
from .state import _EngineState
from .types import _AnalysisInternal


def _validated_threshold(value: float | None) -> float | None:
    """校验用户传入的阈值必须落在 [0, 1] 内；None 原样返回喵。"""
    if value is None:
        return None
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("threshold 必须在 0 到 1 之间")
    return value


class _EngineMatchingMixin(_EngineState):
    """匹配决策相关的方法：阈值判定、候选排序和歧义复核都归这里喵。"""

    def _recording_decision(
        self,
        profiles: GallerySearchSnapshot,
        embedding: np.ndarray | None,
        ranked: list[dict],
        threshold: float | None,
        corroborate: bool,
    ) -> GalleryDecision:
        """在基础匹配决策上做“库内对比度”复核，返回最终的 `GalleryDecision` 喵。"""
        decision = decide_match(ranked, self.config, threshold)
        # 仅对未显式设阈值的默认配方启用复核：要求第一名在声纹库里
        # 真能形成中心化对比，否则降级为 AMBIGUOUS。
        if (
            corroborate
            and decision.status is RecognitionStatus.IDENTIFIED
            and embedding is not None
            and ranked[0]["threshold"] is None
            and ranked[0]["gallery_threshold"] is None
            and not profiles.supports_centered(
                embedding,
                ranked[0]["speaker_id"],
                decision.threshold,
                self.config.match_margin,
            )
        ):
            return GalleryDecision(
                RecognitionStatus.AMBIGUOUS,
                "insufficient_gallery_contrast",
                decision.threshold,
                decision.margin,
            )
        return decision

    def _match_span(
        self,
        index: int,
        start: float,
        end: float,
        embedding: np.ndarray,
        profiles: GallerySearchSnapshot,
        threshold: float | None,
        corroborate: bool,
    ) -> RegionMatch:
        """对单个时间片段做库内检索与判定，返回该片段的匹配记录喵。"""
        # 只取前 2 名，判定逻辑需要第二名来计算 margin 之类的对比信息。
        ranked = profiles.search(embedding, top_k=2)
        decision = self._recording_decision(
            profiles, embedding, ranked, threshold, corroborate
        )
        accepted = decision.status is RecognitionStatus.IDENTIFIED
        return RegionMatch(
            index=index,
            start_seconds=start,
            end_seconds=end,
            speaker_id=ranked[0]["speaker_id"] if accepted else None,
            display_name=ranked[0]["display_name"] if accepted else None,
            score=float(ranked[0]["score"]) if ranked else None,
        )

    def _region_matches(
        self,
        internal: _AnalysisInternal,
        profiles: GallerySearchSnapshot,
        threshold: float | None,
        corroborate: bool = False,
    ) -> tuple[RegionMatch, ...]:
        """逐区域做匹配；片段首尾若明确指向不同说话人，就拆成两条记录喵。"""
        rows: list[RegionMatch] = []
        for region in internal.regions:
            # 被拒区域或没有区域级嵌入的直接跳过。
            if not region.report.accepted or region.embedding is None:
                continue
            report = region.report
            # 一个 VAD 片段内部可能中途换了人却没有停顿，所以只在首尾两个
            # 完整且互不重叠的窗口上单独取证据。
            if len(profiles) >= 2 and len(region.windows) >= 2:
                full = [win for win in region.windows if win.weight == 1.0]
                if full and full[0].end_seconds <= full[-1].start_seconds:
                    first, last = (
                        self._match_span(
                            report.index,
                            win.start_seconds,
                            win.end_seconds,
                            win.embedding,
                            profiles,
                            threshold,
                            corroborate,
                        )
                        for win in (full[0], full[-1])
                    )
                    if (
                        first.speaker_id
                        and last.speaker_id
                        and first.speaker_id != last.speaker_id
                    ):
                        # 首尾都认出人但认成不同的人，说明区域里确实有换人，保留两条。
                        rows.extend((first, last))
                        continue
            rows.append(
                self._match_span(
                    report.index,
                    report.start_seconds,
                    report.end_seconds,
                    region.embedding,
                    profiles,
                    threshold,
                    corroborate,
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
        """开放集辨认：分析音频、在声纹库里排序并给出候选、分区域匹配与最终状态喵。"""
        threshold = _validated_threshold(threshold)
        internal = self._analyze_internal(source)
        report = internal.report
        requested_top_k = self.config.top_k if top_k is None else max(1, int(top_k))
        inconsistent = report.reason == "inconsistent_speaker_windows"
        # 不一致输入不在这里提前返回，后面要把它改写成 AMBIGUOUS 并保留候选。
        if report.status is not AnalysisStatus.READY and not inconsistent:
            return IdentificationResult(
                status=RecognitionStatus.NO_SPEECH
                if report.status is AnalysisStatus.NO_SPEECH
                else RecognitionStatus.LOW_QUALITY,
                reason=report.reason,
                speaker_id=None,
                display_name=None,
                score=None,
                threshold=self.config.match_threshold
                if threshold is None
                else threshold,
                margin=None,
                candidates=(),
                region_matches=(),
                analysis=report,
            )

        snr = report.quality.estimated_snr_db
        # 这些默认干净输入配方会复核原始分数。显式校准过的阈值保持其
        # 原来的分数空间，不参与复核。
        default_recipe = (
            threshold is None
            and self.config.embedding_model
            in ("eres2net_base", "eres2net_wespeaker", "titanet_large")
            and self.config.use_full_context_embedding
            and not self.config.legacy_raw_context
            and self.config.match_threshold
            == SPEAKER_MODEL_MATCH_THRESHOLDS[self.config.embedding_model]
        )
        # 15 dB 以上算干净输入，才值得开启库内对比复核。
        corroborate = default_recipe and snr is not None and snr >= 15.0
        # 持续的底噪会压缩帧电平，可能让真实录音偏离所有干净注册样本，
        # 所以动态范围 ≥ 15 dB 时才额外检查注册样本支持度。
        check_samples = (
            default_recipe
            and internal.full_context_level_range_db is not None
            and internal.full_context_level_range_db >= 15.0
        )
        profiles = self.gallery.search_snapshot(include_enrollments=check_samples)
        ranked = (
            profiles.search(internal.embedding, top_k=requested_top_k + 1)
            if internal.embedding is not None
            else []
        )
        # 多取一名用于算相邻候选的分数间隔；最后只保留 `requested_top_k` 条。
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
        decision = self._recording_decision(
            profiles, internal.embedding, ranked, threshold, corroborate
        )
        status, reason = decision.status, decision.reason
        # 默认配方下，如果注册样本里没有一个支持这次录音，就把 IDENTIFIED 降成 UNKNOWN。
        if (
            check_samples
            and status is RecognitionStatus.IDENTIFIED
            and internal.embedding is not None
            and ranked[0]["threshold"] is None
            and ranked[0]["gallery_threshold"] is None
            and not profiles.supports_recording(
                internal.embedding, ranked[0]["speaker_id"]
            )
        ):
            status, reason = (
                RecognitionStatus.UNKNOWN,
                "insufficient_enrollment_support",
            )
        region_matches = self._region_matches(
            internal, profiles, threshold, corroborate
        )
        matched_ids = {
            row.speaker_id for row in region_matches if row.speaker_id is not None
        }
        # 区域里命中了多个不同说话人时直接覆盖为 MULTIPLE_SPEAKERS，
        # 并区分是同一区域里换了人还是不同区域各认出一个。
        if len(matched_ids) > 1:
            status = RecognitionStatus.MULTIPLE_SPEAKERS
            reason = (
                "different_profiles_matched_within_region"
                if len({r.index for r in region_matches}) < len(region_matches)
                else "different_profiles_matched_in_different_regions"
            )
        elif inconsistent or (
            len(internal.windows) >= 2
            and internal.consistency < self.config.min_input_consistency
        ):
            status = RecognitionStatus.AMBIGUOUS
            reason = "inconsistent_speaker_windows"
        identified = status is RecognitionStatus.IDENTIFIED
        return IdentificationResult(
            status=status,
            reason=reason,
            speaker_id=candidates[0].speaker_id if identified else None,
            display_name=candidates[0].display_name if identified else None,
            score=candidates[0].score if candidates else None,
            threshold=decision.threshold,
            margin=decision.margin,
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
        """对指定说话人做 1:1 验证，返回匹配状态、分数与生效阈值喵。"""
        threshold = _validated_threshold(threshold)
        profile = self.gallery.get_profile(speaker_id)
        # 生效阈值优先级：调用方显式阈值 > 单说话人阈值 > 整库校准阈值 > 配置默认。
        effective_threshold = match_cutoff(
            profile, self.config.match_threshold, threshold
        )
        internal = self._analyze_internal(source)
        report = internal.report
        if report.status is not AnalysisStatus.READY or internal.embedding is None:
            return VerificationResult(
                status=VerificationStatus.NO_SPEECH
                if report.status is AnalysisStatus.NO_SPEECH
                else VerificationStatus.LOW_QUALITY,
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
        # 分数过关但窗口足够多时，再检查是否命中了多个说话人；
        # 是多说话人就把验证结果压成 LOW_QUALITY。
        if accepted and len(internal.windows) >= 2:
            matched_ids = {
                row.speaker_id
                for row in self._region_matches(
                    internal, self.gallery.search_snapshot(), threshold
                )
                if row.speaker_id is not None
            }
            if len(matched_ids) > 1:
                return VerificationResult(
                    status=VerificationStatus.LOW_QUALITY,
                    verified=False,
                    reason="multiple_speakers",
                    speaker_id=speaker_id,
                    display_name=profile["display_name"],
                    score=None,
                    threshold=effective_threshold,
                    analysis=report,
                )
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
        """计算两段音频的说话人相似度（归一化 embedding 点积）；任一方不可用则抛错喵。"""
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
        pairs: Iterable[tuple[AudioInput, AudioInput, TrialLabel]],
        *,
        target_far: float = 0.01,
    ) -> CalibrationReport:
        """把带标签的音频配对逐对打分，再交给 `compute_calibration` 出校准报告喵。"""
        target_far = _target_far(target_far)
        scores: list[float] = []
        labels: list[bool] = []
        # pairs 可以是逐条提供 PCM 的生成器，先检查本对标签，不保留整批录音。
        for left, right, same_speaker in pairs:
            labels.append(_same_speaker(same_speaker))
            scores.append(self.pair_similarity(left, right))
        return compute_calibration(scores, labels, target_far=target_far)
