"""Final conventional-route fallback, candidate selection, and identity mapping."""

from __future__ import annotations

import numpy as np

from ..embedding import l2_normalize
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .constants import (
    _WINDOWED_GATING_CLEAN_MARGIN,
    _WINDOWED_GATING_CLEAN_SIMILARITY,
    _WINDOWED_GATING_HOP_SECONDS,
    _WINDOWED_GATING_WINDOW_SECONDS,
)
from .context import _DecomposerContext
from .turn_refinement import split_recurrent_voices
from .types import _ConventionalState, _SpeechCandidate


class SpeechFinalizationMixin(_DecomposerContext):
    """Finalize conventional speech candidates and their cluster identifiers."""

    def _finalize_conventional_candidates(
        self, state: _ConventionalState
    ) -> tuple[list[_SpeechCandidate], np.ndarray, list[str]]:
        self._extract_diarization_without_extractor(state)
        windowed_diagnostics = list(
            dict.fromkeys(
                diagnostic
                for candidate in state.candidates
                for diagnostic in candidate.window_diagnostics
            )
        )
        if state.using_windowed_separation:
            windowed_diagnostics.extend(self._gate_windowed_candidates(state))
            windowed_candidates_before_selection = len(state.candidates)
            state.candidates = self._select_windowed_final_candidates(
                state.candidates, state.estimated_target
            )
            pruned = windowed_candidates_before_selection - len(state.candidates)
            if pruned:
                windowed_diagnostics.append(
                    f"windowed_final_candidates_pruned:{pruned}"
                )
            self._refresh_windowed_residual(state)
        else:
            state.candidates = self._select_final_candidates(
                state.candidates, state.estimated_target
            )
            if state.prefer_diarization_extraction:
                self._refine_diarization_tracks(state)
        self._assign_unique_cluster_ids(state)
        state.warnings.extend(dict.fromkeys(windowed_diagnostics))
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
        if state.using_windowed_separation:
            state.candidates = candidates
            self._refresh_windowed_residual(state)
        candidates.sort(key=lambda item: item.start)
        return candidates, state.residual, state.warnings

    def _refine_diarization_tracks(self, state: _ConventionalState) -> None:
        cfg = self.config
        if (
            cfg.num_speakers > 0
            or not cfg.enable_blind_speaker_discovery
            or not cfg.enforce_extraction_consistency
        ):
            return
        for index, candidate in enumerate(list(state.candidates)):
            if len(state.candidates) >= cfg.max_speakers:
                break
            if len(candidate.clips) < 2 or not any(
                origin.endswith("+voxlock") for origin in candidate.origins
            ):
                continue
            rivals = [
                other.embedding for other in state.candidates if other is not candidate
            ]
            pieces = split_recurrent_voices(
                candidate, rivals, self._embedder.embed, self._engine_config, cfg
            )
            if len(pieces) > 1:
                state.candidates[index] = pieces[0]
                state.candidates.extend(pieces[1:])

    def _gate_windowed_candidates(self, state: _ConventionalState) -> list[str]:
        cfg = self.config
        if not (
            cfg.enforce_extraction_consistency
            and cfg.enable_crosstalk_gating
            and len(state.candidates) > 1
        ):
            return []
        candidates = list(state.candidates)
        anchors = self._build_window_gating_anchors(candidates)
        anchor_vectors = [anchor for anchor, _ in anchors]
        gated_candidates: list[_SpeechCandidate] = []
        clean_anchors_used = 0
        dropped_candidates = 0
        strict_anchor_fallbacks = 0
        fallbacks = 0
        for index, candidate in enumerate(candidates):
            if candidate.embedding.size == 0:
                gated_candidates.append(candidate)
                fallbacks += 1
                continue
            rivals = [
                anchor
                for other_index, anchor in enumerate(anchor_vectors)
                if other_index != index and anchor.size > 0
            ]
            target, clean_anchor = anchors[index]
            if clean_anchor:
                normalized_target = l2_normalize(target)
                normalized_rivals = [l2_normalize(item) for item in rivals]
                target_separation = 1.0 - max(
                    (
                        float(np.dot(normalized_target, rival))
                        for rival in normalized_rivals
                    ),
                    default=0.0,
                )
                strict_similarity = max(
                    cfg.extraction_consistency_threshold,
                    min(
                        _WINDOWED_GATING_CLEAN_SIMILARITY,
                        0.35 + target_separation,
                    ),
                )
                strict_margin = max(
                    cfg.extraction_consistency_margin,
                    min(
                        _WINDOWED_GATING_CLEAN_MARGIN,
                        0.33 * target_separation,
                    ),
                )
                gated = self._gate_candidate_regions(
                    candidate,
                    target,
                    rivals,
                    similarity_threshold=strict_similarity,
                    margin_threshold=strict_margin,
                    window_seconds=_WINDOWED_GATING_WINDOW_SECONDS,
                    hop_seconds=_WINDOWED_GATING_HOP_SECONDS,
                )
                if gated is None or gated.duration < cfg.min_speaker_track_seconds:
                    gated = self._gate_candidate_regions(candidate, target, rivals)
                    strict_anchor_fallbacks += 1
            else:
                gated = self._gate_candidate_regions(candidate, target, rivals)
            minimum_kept = (
                cfg.min_speaker_track_seconds
                if clean_anchor
                else max(
                    cfg.min_speaker_track_seconds,
                    0.55 * candidate.duration,
                )
            )
            if gated is not None and gated.duration >= minimum_kept:
                gated.window_evidence = candidate.window_evidence
                gated.window_support = candidate.window_support
                gated.cluster_silhouette = candidate.cluster_silhouette
                gated.window_diagnostics = candidate.window_diagnostics
                gated_candidates.append(gated)
                clean_anchors_used += int(clean_anchor)
            elif clean_anchor:
                dropped_candidates += 1
            else:
                # Preserve the candidate exactly as before gating when the
                # model cannot separate enough of it safely. This avoids
                # deleting a correct speaker because its anonymous centroid
                # happened to resemble another speaker.
                gated_candidates.append(candidate)
                fallbacks += 1
        if not gated_candidates:
            state.candidates = candidates
            state.crosstalk_fallbacks += len(candidates)
            return []
        state.candidates = gated_candidates
        state.crosstalk_fallbacks += fallbacks
        diagnostics: list[str] = []
        if clean_anchors_used:
            diagnostics.append(f"windowed_clean_gating_anchors:{clean_anchors_used}")
        if strict_anchor_fallbacks:
            diagnostics.append(
                f"windowed_strict_gate_fallbacks:{strict_anchor_fallbacks}"
            )
        if dropped_candidates:
            diagnostics.append(f"windowed_gate_dropped_candidates:{dropped_candidates}")
        return diagnostics

    def _refresh_windowed_residual(self, state: _ConventionalState) -> None:
        residual = state.mixture_scaled.copy()
        for candidate in state.candidates:
            residual = residual - candidate.audio
        state.residual = np.ascontiguousarray(residual, dtype=np.float32)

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
