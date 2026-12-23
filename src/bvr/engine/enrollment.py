"""Multi-sample speaker enrollment and prototype persistence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from ..audio import AudioInput
from ..config import SPEAKER_MODEL_MATCH_THRESHOLDS
from ..embedding import mean_cosines_to_others, mean_pairwise_cosine, weighted_aggregate
from ..errors import EnrollmentError
from ..types import AnalysisStatus, EnrollmentResult
from .state import _EngineState
from .types import _clip_unit, _WindowInternal


class _EngineEnrollmentMixin(_EngineState):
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
        # A long recording can dominate the window average. Give each file
        # an independent check against the other enrollment recordings.
        sample_embeddings = [row["embedding"] for row in sample_rows]
        weakest_agreement = float(mean_cosines_to_others(sample_embeddings).min())
        sample_cutoff = self.config.min_enrollment_sample_similarity
        if sample_cutoff is None:
            sample_cutoff = SPEAKER_MODEL_MATCH_THRESHOLDS[self.config.embedding_model]
        if weakest_agreement < sample_cutoff:
            raise EnrollmentError(
                f"注册录音之间的一致性过低（{weakest_agreement:.3f} < {sample_cutoff:.3f}），"
                "可能混入其他说话人或强噪声"
            )
        consistency = min(consistency, weakest_agreement)
        if consistency < self.config.warn_enrollment_consistency:
            warnings.append("low_enrollment_consistency")
        if analyzed == 1 and total_seconds < 6.0:
            warnings.append("enroll_multiple_samples_for_better_robustness")

        if self.config.use_full_context_embedding:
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
