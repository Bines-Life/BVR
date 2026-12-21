"""SepFormer three-stream frontend, echo collapse, and closed-mask extraction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal import correlate

from ..audio import (
    remove_dc,
)
from ..embedding import (
    l2_normalize,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class SepFormerInitialMixin(_DecomposerContext):
    """SepFormer three-stream frontend, echo collapse, and closed-mask extraction."""

    def _separate_initial_speakers(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        if self.config.continuous_sepformer_stems:
            return self._separate_initial_speakers_continuous(
                mixture,
                prototypes,
                diarization_cluster_ids,
                estimated_target,
                next_cluster_id,
            )
        return self._separate_initial_speakers_gated(
            mixture,
            prototypes,
            diarization_cluster_ids,
            estimated_target,
            next_cluster_id,
        )

    @staticmethod
    def _lagged_waveform_correlation(
        first: np.ndarray,
        second: np.ndarray,
        sample_rate: int,
        *,
        min_lag_seconds: float = 0.025,
        max_lag_seconds: float = 0.60,
    ) -> float:
        """Return peak normalized correlation at a nonzero echo-like delay."""
        length = min(len(first), len(second))
        if length <= 1 or sample_rate <= 0:
            return 0.0
        left = remove_dc(first[:length]).astype(np.float64)
        right = remove_dc(second[:length]).astype(np.float64)
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 1e-12:
            return 0.0
        min_lag = max(1, round(min_lag_seconds * sample_rate))
        max_lag = min(length - 1, round(max_lag_seconds * sample_rate))
        if min_lag > max_lag:
            return 0.0
        values = correlate(left, right, mode="full", method="fft")
        center = len(right) - 1
        negative = values[max(0, center - max_lag) : max(0, center - min_lag + 1)]
        positive = values[
            min(len(values), center + min_lag) : min(len(values), center + max_lag + 1)
        ]
        peaks = [
            float(np.max(np.abs(side))) for side in (negative, positive) if len(side)
        ]
        return max(peaks, default=0.0) / denominator

    @classmethod
    def _group_echo_speaker_stems(
        cls,
        ranked: Sequence[tuple[int, float, _SpeechCandidate]],
        raw_stems: Sequence[np.ndarray],
        sample_rate: int,
    ) -> list[list[tuple[int, float, _SpeechCandidate]]]:
        """Unite active stems that contain delayed copies of one voice.

        Distinct overlapping speakers can have similar voiceprints or
        zero-lag correlation under heavy overlap. A consistent nonzero-lag
        waveform peak, together with a close voiceprint, instead indicates
        that two masks are direct and reflected versions of one voice.
        """
        parent = list(range(len(ranked)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left: int, right: int) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                parent[right_root] = left_root

        vectors = [l2_normalize(item[2].embedding) for item in ranked]
        for left in range(len(ranked)):
            for right in range(left + 1, len(ranked)):
                similarity = float(np.dot(vectors[left], vectors[right]))
                if similarity < 0.75:
                    continue
                lagged = cls._lagged_waveform_correlation(
                    raw_stems[ranked[left][0]],
                    raw_stems[ranked[right][0]],
                    sample_rate,
                )
                if lagged >= 0.20:
                    union(left, right)

        grouped: dict[int, list[tuple[int, float, _SpeechCandidate]]] = {}
        for position, item in enumerate(ranked):
            grouped.setdefault(find(position), []).append(item)
        return list(grouped.values())

    def _recover_distinct_stems(
        self,
        selected: list[tuple[int, float, _SpeechCandidate]],
        alternatives: list[tuple[int, float, _SpeechCandidate]],
    ) -> list[tuple[int, float, _SpeechCandidate]]:
        """Keep an extra mask only when both views distinguish it from every retained voice."""
        anchors = []
        for _, _, candidate in selected:
            views = self._stem_identity_views(candidate)
            if views is None:
                return []
            anchors.append(views)
        extra: list[tuple[int, float, _SpeechCandidate]] = []
        for item in alternatives:
            if len(selected) + len(extra) >= self.config.max_speakers:
                break
            views = self._stem_identity_views(item[2])
            if views is None:
                continue
            own = float(views[0] @ views[1])
            if any(
                float(np.max(views @ other.T)) + self._engine_config.match_margin
                >= min(own, float(other[0] @ other[1]))
                for other in anchors
            ):
                continue
            extra.append(item)
            anchors.append(views)
        return extra

    def _separate_initial_speakers_gated(
        self,
        mixture: np.ndarray,
        prototypes: dict[int, np.ndarray],
        diarization_cluster_ids: set[int],
        estimated_target: int,
        next_cluster_id: int,
    ) -> tuple[
        np.ndarray,
        list[_SpeechCandidate],
        int,
        set[int],
        int,
        bool,
    ]:
        """Blind-separate up to three streams before residual discovery.

        SepFormer-Libri3Mix is not a speaker counter: it always returns three
        streams, including silent or redundant masks for mixtures with fewer
        speakers. Active streams are therefore identified by their correlation
        with the mixture, capped or extended using independent diarization
        evidence, and only the selected streams are fitted back into mixture
        amplitude before residual recovery continues with VoxLock.
        """
        if self._blind_separator is None:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        raw_stems = self._blind_separator.separate(mixture)
        mixture64 = remove_dc(mixture).astype(np.float64)
        mixture_norm = float(np.linalg.norm(mixture64))
        if mixture_norm <= 1e-12:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        correlations: list[float] = []
        rms_values: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
        max_rms = max(rms_values, default=0.0)
        active_indices = [
            index
            for index, (correlation, rms) in enumerate(zip(correlations, rms_values))
            if correlation >= 0.50 and rms >= 0.20 * max_rms
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        for index in active_indices:
            candidate = self._analyze_candidate(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        normalized = [l2_normalize(item[2].embedding) for item in analyzed]
        max_pair_similarity = 0.0
        for left in range(len(normalized)):
            for right in range(left + 1, len(normalized)):
                max_pair_similarity = max(
                    max_pair_similarity,
                    float(np.dot(normalized[left], normalized[right])),
                )

        active_count = len(analyzed)
        explicit = self.config.num_speakers > 0
        base_count = self.config.num_speakers if explicit else estimated_target
        analyzed_correlations = [item[1] for item in analyzed]
        correlation_balance = (
            min(analyzed_correlations) / max(analyzed_correlations)
            if analyzed_correlations and max(analyzed_correlations) > 1e-12
            else 1.0
        )
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        elif base_count >= 3:
            desired = min(3, active_count)
        elif active_count == 3:
            if (
                base_count <= 1
                and correlation_balance >= 0.75
                and max_pair_similarity < 0.80
            ):
                desired = 3
            elif base_count <= 1:
                desired = 1
            elif correlation_balance >= 0.75 or max_pair_similarity < 0.80:
                desired = 3
            else:
                desired = min(2, base_count)
        elif base_count <= 1:
            desired = 1
        else:
            desired = min(max(base_count, 1), active_count)
        desired = max(1, min(desired, active_count))

        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )
        if explicit:
            groups = [[item] for item in ranked]
        else:
            groups = self._group_echo_speaker_stems(ranked, raw_stems, self.sample_rate)
        echo_collapse = len(groups) < len(ranked)
        selected_groups = groups[:desired]
        recovered_indices: set[int] = set()
        if (
            not explicit
            and self.config.enable_blind_speaker_discovery
            and self.config.enforce_extraction_consistency
            and not echo_collapse
            and len(selected_groups) < min(self.config.max_speakers, len(raw_stems))
        ):
            alternatives = [group[0] for group in groups[desired:]]
            for index, (correlation, rms) in enumerate(zip(correlations, rms_values)):
                if 0.35 <= correlation < 0.50 and rms >= 0.20 * max_rms:
                    candidate = self._analyze_candidate(raw_stems[index], origin)
                    if candidate is not None:
                        alternatives.append((index, correlation, candidate))
            if alternatives:
                alternatives.sort(
                    key=lambda item: item[1] * rms_values[item[0]], reverse=True
                )
                extra = self._recover_distinct_stems(
                    [group[0] for group in selected_groups], alternatives
                )
                recovered_indices.update(index for index, _, _ in extra)
                selected_groups.extend([item] for item in extra)
        selected_items = [item for group in selected_groups for item in group]
        selected_indices = [item[0] for item in selected_items]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )
        coefficient_by_index = {
            index: float(coefficient)
            for index, coefficient in zip(selected_indices, coefficients)
        }

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for group in selected_groups:
            if len(group) == 1:
                index = group[0][0]
                scaled = (raw_stems[index] * coefficient_by_index[index]).astype(
                    np.float32
                )
            else:
                combined = np.zeros(len(mixture), dtype=np.float64)
                for index, _, _ in group:
                    combined += (
                        raw_stems[index].astype(np.float64)
                        * coefficient_by_index[index]
                    )
                scaled = combined.astype(np.float32)
            candidate = self._analyze_candidate(scaled, origin)
            if candidate is None:
                continue
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, prototypes
            )
            if group[0][0] in recovered_indices:
                candidate.origins = (
                    *candidate.origins,
                    "sepformer:voiceprint_recovery",
                )
            if gated_ok is True and matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            elif gated_ok is False:
                crosstalk_fallbacks += 1
            residual = residual - candidate.audio
            next_cluster_id = self._store_blind_candidate(
                candidate,
                candidates,
                prototypes,
                diarization_cluster_ids,
                next_cluster_id,
            )
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            echo_collapse,
        )
