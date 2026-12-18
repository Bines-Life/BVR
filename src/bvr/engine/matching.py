"""Open-set identification, verification, similarity, and calibration."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..audio import AudioInput
from ..calibration import compute_calibration
from ..embedding import l2_normalize
from ..errors import EnrollmentError
from ..gallery import decide_match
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
    if value is None:
        return None
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("threshold 必须在 0 到 1 之间")
    return value


class _EngineMatchingMixin(_EngineState):
    def _region_matches(
        self, internal: _AnalysisInternal, threshold: float | None
    ) -> tuple[RegionMatch, ...]:
        rows: list[RegionMatch] = []
        for region in internal.regions:
            if not region.report.accepted or region.embedding is None:
                continue
            matches = self.gallery.search(region.embedding, top_k=2)
            decision = decide_match(matches, self.config, threshold)
            accepted = decision.status is RecognitionStatus.IDENTIFIED
            rows.append(
                RegionMatch(
                    index=region.report.index,
                    start_seconds=region.report.start_seconds,
                    end_seconds=region.report.end_seconds,
                    speaker_id=matches[0]["speaker_id"] if accepted else None,
                    display_name=matches[0]["display_name"] if accepted else None,
                    score=float(matches[0]["score"]) if matches else None,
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
        threshold = _validated_threshold(threshold)
        internal = self._analyze_internal(source)
        report = internal.report
        requested_top_k = self.config.top_k if top_k is None else max(1, int(top_k))
        inconsistent = report.reason == "inconsistent_speaker_windows"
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

        ranked = (
            self.gallery.search(internal.embedding, top_k=requested_top_k + 1)
            if internal.embedding is not None
            else []
        )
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
        decision = decide_match(ranked, self.config, threshold)
        status, reason = decision.status, decision.reason
        region_matches = self._region_matches(internal, threshold)
        matched_ids = {
            row.speaker_id for row in region_matches if row.speaker_id is not None
        }
        if len(matched_ids) > 1:
            status = RecognitionStatus.MULTIPLE_SPEAKERS
            reason = "different_profiles_matched_in_different_regions"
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
        threshold = _validated_threshold(threshold)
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
