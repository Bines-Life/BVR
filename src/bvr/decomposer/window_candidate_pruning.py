"""Evidence-based pruning and clean anchors for windowed speaker tracks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..embedding import l2_normalize
from ..errors import BvrError
from .constants import (
    _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY,
    _WINDOWED_GATING_MIN_ANCHOR_SECONDS,
    _WINDOWED_MAX_REDUNDANT_EXCLUSIVE_ENERGY,
    _WINDOWED_MERGE_MIN_ADVANTAGE_SECONDS,
    _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY,
    _WINDOWED_RESIDUAL_GAIN_THRESHOLD,
    _WINDOWED_SAME_SPEAKER_MERGE_SIMILARITY,
    _WINDOWED_WEAK_CLUSTER_SILHOUETTE,
)
from .context import _DecomposerContext
from .types import _SpeechCandidate
from .window_candidate_evidence import (
    _active_waveform_correlation,
    _clip_overlap_seconds,
    _dominance_intervals,
    _exclusive_energy_ratios,
    _frame_energies,
    _merge_complementary_same_speaker,
    _residual_gain,
    _window_candidate_quality,
)


class WindowCandidatePruningMixin(_DecomposerContext):
    """Prune duplicated windowed clusters and build clean gating anchors."""

    def _prune_windowed_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        *,
        mixture: np.ndarray | None = None,
    ) -> tuple[list[_SpeechCandidate], dict[str, int]]:
        """Remove repeated or mixed residual clusters after stitching."""
        candidate_list = list(candidates)
        if len(candidate_list) <= 1:
            return candidate_list, {
                "duplicate_dropped": 0,
                "duplicate_merged": 0,
                "redundant_dropped": 0,
            }
        exclusive_ratios = dict(
            zip(
                (id(candidate) for candidate in candidate_list),
                _exclusive_energy_ratios(candidate_list),
                strict=True,
            )
        )
        ordered_candidates = sorted(
            candidate_list,
            key=lambda candidate: _window_candidate_quality(
                candidate,
                exclusive_ratios[id(candidate)],
            ),
            reverse=True,
        )
        duplicate_dropped = 0
        duplicate_merged = 0
        redundant_dropped = 0
        kept: list[_SpeechCandidate] = []
        for candidate in ordered_candidates:
            exclusive_ratio = exclusive_ratios[id(candidate)]
            duplicate_index: int | None = None
            duplicate_action: str | None = None
            duplicate_kind = "redundant"
            merged_candidate: _SpeechCandidate | None = None
            for index, existing_candidate in enumerate(kept):
                similarity = float(
                    np.dot(
                        l2_normalize(candidate.embedding),
                        l2_normalize(existing_candidate.embedding),
                    )
                )
                waveform_similarity = _active_waveform_correlation(
                    existing_candidate, candidate
                )
                overlap = _clip_overlap_seconds(existing_candidate, candidate)
                overlap_ratio = overlap / max(
                    1e-9,
                    min(existing_candidate.duration, candidate.duration),
                )
                low_exclusive = (
                    exclusive_ratio <= _WINDOWED_MAX_REDUNDANT_EXCLUSIVE_ENERGY
                )
                silhouette = candidate.cluster_silhouette
                gain = _residual_gain(candidate, kept, mixture)
                weak_cluster = (
                    silhouette is not None
                    and silhouette < _WINDOWED_WEAK_CLUSTER_SILHOUETTE
                ) or (gain is not None and gain <= _WINDOWED_RESIDUAL_GAIN_THRESHOLD)
                if (
                    similarity >= self.config.duplicate_similarity
                    and overlap_ratio <= 0.25
                ):
                    duplicate_index = index
                    duplicate_action = "merge"
                    break
                if (
                    low_exclusive
                    and similarity >= _WINDOWED_SAME_SPEAKER_MERGE_SIMILARITY
                    and waveform_similarity >= _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                ):
                    trial_merged, advantage_seconds = _merge_complementary_same_speaker(
                        existing_candidate,
                        candidate,
                        [
                            item
                            for other_index, item in enumerate(kept)
                            if other_index != index
                        ],
                        mixture,
                        self.sample_rate,
                    )
                    if advantage_seconds >= _WINDOWED_MERGE_MIN_ADVANTAGE_SECONDS:
                        duplicate_index = index
                        duplicate_action = "merge"
                        merged_candidate = trial_merged
                        break
                redundant = (
                    low_exclusive
                    and waveform_similarity >= _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                    and (
                        waveform_similarity
                        >= _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                        or similarity >= 0.80
                        or weak_cluster
                    )
                )
                if redundant:
                    duplicate_index = index
                    duplicate_action = "drop"
                    if similarity >= 0.88 and (
                        waveform_similarity
                        >= _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                    ):
                        duplicate_kind = "duplicate"
                    break

            if duplicate_index is None:
                kept.append(candidate)
                continue
            existing_candidate = kept[duplicate_index]
            if duplicate_action == "drop":
                if duplicate_kind == "duplicate":
                    duplicate_dropped += 1
                else:
                    redundant_dropped += 1
                continue
            merged = (
                merged_candidate
                if merged_candidate is not None
                else self._merge_candidates(existing_candidate, candidate)
            )
            merged.window_evidence = max(
                existing_candidate.window_evidence or 0.0,
                candidate.window_evidence or 0.0,
            )
            merged.window_support = (existing_candidate.window_support or 0) + (
                candidate.window_support or 0
            )
            merged.cluster_silhouette = max(
                existing_candidate.cluster_silhouette
                if existing_candidate.cluster_silhouette is not None
                else -2.0,
                candidate.cluster_silhouette
                if candidate.cluster_silhouette is not None
                else -2.0,
            )
            kept[duplicate_index] = merged
            duplicate_merged += 1

        kept.sort(key=lambda candidate: candidate.start)
        return kept, {
            "duplicate_dropped": duplicate_dropped,
            "duplicate_merged": duplicate_merged,
            "redundant_dropped": redundant_dropped,
        }

    def _build_window_gating_anchors(
        self,
        candidates: Sequence[_SpeechCandidate],
    ) -> list[tuple[np.ndarray, bool]]:
        """Build local embeddings from regions where each stem dominates rivals."""
        if len(candidates) <= 1:
            return [
                (l2_normalize(candidate.embedding), False) for candidate in candidates
            ]
        energies, starts, frame_samples = _frame_energies(candidates, self.sample_rate)
        anchors: list[tuple[np.ndarray, bool]] = []
        for index, candidate in enumerate(candidates):
            intervals = _dominance_intervals(
                energies,
                starts,
                frame_samples,
                self.sample_rate,
                index,
            )
            duration = sum(end - start for start, end in intervals)
            if duration >= _WINDOWED_GATING_MIN_ANCHOR_SECONDS:
                try:
                    anchor = self._embed_track(candidate.audio, intervals)
                    anchors.append((l2_normalize(anchor), True))
                    continue
                except (BvrError, OSError, RuntimeError, ValueError):
                    pass
            anchors.append((l2_normalize(candidate.embedding), False))
        return anchors

    def _select_windowed_final_candidates(
        self,
        candidates: Sequence[_SpeechCandidate],
        estimated_target: int,
    ) -> list[_SpeechCandidate]:
        """Enforce explicit limits while preserving independently evidenced speakers."""
        if not candidates:
            return []
        limit = min(len(candidates), self.config.max_speakers)
        if self.config.num_speakers > 0:
            limit = min(limit, self.config.num_speakers)
        exclusive_ratios = dict(
            zip(
                (id(candidate) for candidate in candidates),
                _exclusive_energy_ratios(candidates),
                strict=True,
            )
        )
        ranked = sorted(
            candidates,
            key=lambda candidate: _window_candidate_quality(
                candidate,
                exclusive_ratios[id(candidate)],
            ),
            reverse=True,
        )
        if self.config.num_speakers > 0:
            return ranked[:limit]
        expected = min(max(estimated_target, 1), limit)
        selected: list[_SpeechCandidate] = []
        for candidate in ranked:
            if len(selected) >= limit:
                break
            if len(selected) < expected:
                selected.append(candidate)
                continue
            maximum_waveform = max(
                (
                    _active_waveform_correlation(existing, candidate)
                    for existing in selected
                ),
                default=0.0,
            )
            silhouette = candidate.cluster_silhouette
            independent = (
                maximum_waveform < _WINDOWED_DUPLICATE_WAVEFORM_SIMILARITY
                or exclusive_ratios[id(candidate)] >= 0.10
                or (
                    silhouette is not None
                    and silhouette >= 0.15
                    and maximum_waveform < _WINDOWED_MIXED_RESIDUAL_WAVEFORM_SIMILARITY
                )
            )
            if independent:
                selected.append(candidate)
        selected.sort(key=lambda candidate: candidate.start)
        return selected
