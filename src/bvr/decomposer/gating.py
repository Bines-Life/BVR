"""Crosstalk gating and stem-level candidate analysis."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..audio import (
    normalize_level,
    rms_dbfs,
)
from ..embedding import (
    extract_windows,
    l2_normalize,
)
from ..errors import BvrError
from ..timeline import (
    merge_intervals,
)
from .audio_ops import (
    _fade_regions,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class GatingMixin(_DecomposerContext):
    """Crosstalk gating and stem-level candidate analysis."""

    def _gate_candidate_regions(
        self,
        candidate: _SpeechCandidate,
        target: np.ndarray,
        rivals: Sequence[np.ndarray],
        *,
        similarity_threshold: float | None = None,
        margin_threshold: float | None = None,
        window_seconds: float | None = None,
        hop_seconds: float | None = None,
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
        minimum_similarity = (
            cfg.extraction_consistency_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        minimum_margin = (
            cfg.extraction_consistency_margin
            if margin_threshold is None
            else float(margin_threshold)
        )
        gating_config = replace(
            self._engine_config,
            embedding_window_seconds=(
                self._engine_config.embedding_window_seconds
                if window_seconds is None
                else float(window_seconds)
            ),
            embedding_hop_seconds=(
                self._engine_config.embedding_window_seconds
                if hop_seconds is None
                else float(hop_seconds)
            ),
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
                similarity = float(np.dot(window.embedding, normalized_target))
                competitor = (
                    max(
                        float(np.dot(window.embedding, rival))
                        for rival in normalized_rivals
                    )
                    if normalized_rivals
                    else None
                )
                margin = similarity - competitor if competitor is not None else None
                if similarity < minimum_similarity or (
                    margin is not None and margin < minimum_margin
                ):
                    continue
                window_start = max(
                    start, (first + window.start_sample) / self.sample_rate
                )
                window_end = min(end, (first + window.end_sample) / self.sample_rate)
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
            identity_needs_vad=candidate.identity_needs_vad,
            cluster_id=candidate.cluster_id,
            cluster_similarity=candidate.cluster_similarity,
            competitor_similarity=candidate.competitor_similarity,
            crosstalk_gated_seconds=max(0.0, candidate.duration - total_duration),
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
            vector for item_id, vector in prototypes.items() if item_id != cluster_id
        ]
        gated = self._gate_candidate_regions(candidate, prototypes[cluster_id], rivals)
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
        stems therefore stay continuous. Record the full-span clip so the
        gallery can find voiced intervals independently when naming it.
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
            identity_needs_vad=True,
        )
