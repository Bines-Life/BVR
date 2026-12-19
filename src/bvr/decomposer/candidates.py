"""Candidate analysis, deduplication, crosstalk gating, and selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import (
    normalize_level,
    rms_dbfs,
)
from ..embedding import (
    l2_normalize,
    weighted_aggregate,
)
from ..timeline import (
    merge_intervals,
)
from ..vad import SpeechSegment
from .audio_ops import (
    _fade_regions,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class CandidateMixin(_DecomposerContext):
    """Candidate analysis, deduplication, crosstalk gating, and selection."""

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
            identity_needs_vad=first.identity_needs_vad or second.identity_needs_vad,
            speaker_id=first.speaker_id or second.speaker_id,
            display_name=first.display_name or second.display_name,
            identity_score=max(identity_scores) if identity_scores else None,
            identity_ambiguous=(first.identity_ambiguous or second.identity_ambiguous),
            cluster_id=first.cluster_id
            if first.cluster_id is not None
            else second.cluster_id,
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
                origin.startswith("diarization:") for origin in candidate.origins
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
            np.sqrt(np.mean(np.square(excerpt, dtype=np.float64))) * min(3.0, duration)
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
            item for item in ranked[expected:limit] if item.duration >= minimum_extra
        )
        return selected[:limit]
