"""Final conventional-route fallback, candidate selection, and identity mapping."""

from __future__ import annotations

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .types import _ConventionalState, _SpeechCandidate


class SpeechFinalizationMixin(_DecomposerContext):
    """Finalize conventional speech candidates and their cluster identifiers."""

    def _finalize_conventional_candidates(
        self, state: _ConventionalState
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        self._extract_diarization_without_extractor(state)
        if not state.using_windowed_separation:
            state.candidates = self._select_final_candidates(
                state.candidates, state.estimated_target
            )
        self._assign_unique_cluster_ids(state)
        if state.mismatch_rejections:
            state.warnings.append(
                f"extraction_cluster_mismatch:{state.mismatch_rejections}"
            )
        if state.crosstalk_fallbacks:
            state.warnings.append(
                f"crosstalk_gate_fallbacks:{state.crosstalk_fallbacks}"
            )
        self._assign_known_identities(state.candidates)
        ambiguous_identities = sum(
            candidate.identity_ambiguous for candidate in state.candidates
        )
        if ambiguous_identities:
            state.warnings.append(
                f"ambiguous_speaker_identities:{ambiguous_identities}"
            )
        candidates = self._deduplicate_known(state.candidates)
        candidates.sort(key=lambda item: item.start)
        return candidates, state.residual, state.warnings

    def _extract_diarization_without_extractor(self, state: _ConventionalState) -> None:
        cfg = self.config
        diarization = state.diarization
        if self._extractor is not None or diarization is None:
            return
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
                state.mixture_scaled,
                self.sample_rate,
                intervals,
                fade_ms=cfg.fade_ms,
            )
            candidate = self._analyze_candidate(proposed, f"diarization:{speaker}")
            if candidate is None:
                continue
            candidate.cluster_id = speaker
            target = state.prototypes.get(speaker)
            if target is not None:
                rivals = [
                    vector
                    for item_id, vector in state.prototypes.items()
                    if item_id != speaker
                ]
                similarity, competitor, _ = self._target_match(
                    candidate.embedding, target, rivals
                )
                candidate.cluster_similarity = similarity
                candidate.competitor_similarity = competitor
            state.candidates.append(candidate)
        union = merge_intervals(
            [(segment.start, segment.end) for segment in diarization.segments]
        )
        speech_mask = _fade_regions(
            state.mixture_scaled,
            self.sample_rate,
            union,
            fade_ms=cfg.fade_ms,
        )
        state.residual = state.mixture_scaled - speech_mask

    def _assign_unique_cluster_ids(self, state: _ConventionalState) -> None:
        cluster_winners: dict[int, tuple[tuple[float, float], int]] = {}
        for candidate in state.candidates:
            if candidate.cluster_id is None:
                continue
            score = (
                candidate.cluster_similarity
                if candidate.cluster_similarity is not None
                else -1.0,
                candidate.duration,
            )
            current = cluster_winners.get(candidate.cluster_id)
            if current is None or score > current[0]:
                cluster_winners[candidate.cluster_id] = (score, id(candidate))
        used_clusters: set[int] = set()
        for candidate in sorted(state.candidates, key=lambda item: item.start):
            current_cluster = candidate.cluster_id
            winner = (
                cluster_winners.get(current_cluster)
                if current_cluster is not None
                else None
            )
            if (
                current_cluster is not None
                and current_cluster not in used_clusters
                and winner is not None
                and winner[1] == id(candidate)
            ):
                used_clusters.add(current_cluster)
                continue
            candidate.cluster_id = state.next_cluster_id
            state.next_cluster_id += 1
            candidate.cluster_similarity = None
            candidate.competitor_similarity = None
