"""Open-set identification, verification, similarity, and calibration."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..audio import AudioInput
from ..calibration import compute_calibration
from ..embedding import l2_normalize
from ..errors import EnrollmentError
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


class _EngineMatchingMixin(_EngineState):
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
