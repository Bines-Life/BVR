"""Continuous SepFormer frontend used for reverberant or noisy recordings."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import (
    normalize_level,
    remove_dc,
)
from ..embedding import (
    extract_windows,
    mean_pairwise_cosine,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class SepFormerContinuousMixin(_DecomposerContext):
    """Continuous SepFormer frontend used for reverberant or noisy recordings."""

    def _separate_initial_speakers_continuous(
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
        consistencies: list[float] = []
        for stem in raw_stems:
            centered = remove_dc(stem).astype(np.float64)
            rms_values.append(float(np.sqrt(np.mean(centered * centered))))
            correlations.append(
                abs(float(np.dot(centered, mixture64)))
                / max(1e-12, float(np.linalg.norm(centered)) * mixture_norm)
            )
            normalized_stem = normalize_level(
                stem,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            windows = extract_windows(
                self._embedder,
                normalized_stem,
                self._engine_config,
            )
            consistencies.append(
                mean_pairwise_cosine([window.embedding for window in windows])
                if windows
                else 0.0
            )
        max_rms = max(rms_values, default=0.0)
        max_correlation = max(correlations, default=0.0)
        correlation_balance = (
            min(correlations) / max_correlation if max_correlation > 1e-12 else 1.0
        )
        sorted_rms = sorted(rms_values)
        median_rms = sorted_rms[len(sorted_rms) // 2] if sorted_rms else 0.0
        active_indices = [
            index
            for index, (correlation, rms, consistency) in enumerate(
                zip(correlations, rms_values, consistencies)
            )
            if rms >= 0.07 * max_rms
            and (correlation >= 0.50 or consistency >= 0.55)
            and not (
                correlation_balance < 0.60
                and rms >= max(1.5 * median_rms, 0.5 * max_rms)
                and consistency < 0.50
                and sum(
                    other_rms >= 0.08 * max_rms
                    for other_index, other_rms in enumerate(rms_values)
                    if other_index != index
                )
                >= 2
            )
        ]
        if not active_indices:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        origin = "sepformer:sepformer_3mix"
        analyzed: list[tuple[int, float, _SpeechCandidate]] = []
        analyzed_by_index: dict[int, _SpeechCandidate] = {}
        for index in active_indices:
            candidate = self._analyze_separated_stem(raw_stems[index], origin)
            if candidate is not None:
                analyzed.append((index, correlations[index], candidate))
                analyzed_by_index[index] = candidate
        if not analyzed:
            return mixture.copy(), [], next_cluster_id, set(), 0, False

        active_count = len(analyzed)
        explicit = self.config.num_speakers > 0
        if explicit:
            desired = min(self.config.num_speakers, active_count)
        else:
            # Active-stem filtering is deliberately independent from the
            # diarization count. Reverb and babble destabilize the slot
            # clustering before separation, while SepFormer still exposes
            # coherent active streams. Diarization is used for identity
            # association, not to erase already separated speakers.
            desired = active_count
        desired = max(1, min(desired, active_count))

        ranked = sorted(
            analyzed,
            key=lambda item: (
                item[1] * rms_values[item[0]],
                item[2].duration,
            ),
            reverse=True,
        )[:desired]
        selected_indices = [item[0] for item in ranked]
        stem_matrix = np.stack(
            [raw_stems[index] for index in selected_indices], axis=1
        ).astype(np.float64)
        coefficients, *_ = np.linalg.lstsq(
            stem_matrix, mixture.astype(np.float64), rcond=None
        )

        residual = mixture.copy()
        candidates: list[_SpeechCandidate] = []
        covered_clusters: set[int] = set()
        crosstalk_fallbacks = 0
        for index, coefficient in zip(selected_indices, coefficients):
            base_candidate = analyzed_by_index[index]
            candidate = replace(
                base_candidate,
                audio=(base_candidate.audio * float(coefficient)).astype(np.float32),
            )
            matched_cluster = self._associate_blind_candidate(candidate, prototypes)
            if matched_cluster is not None:
                covered_clusters.add(matched_cluster)
            # Keep the continuous stem as the final output, but use the
            # VAD/prototype-gated view for residual accounting. This preserves
            # reverberation tails in the rendered track while still leaving
            # inter-speaker leakage available to later VoxLock passes on clean
            # 4+ speaker mixtures.
            removal_audio = candidate.audio
            removal_view = self._analyze_candidate(candidate.audio, origin)
            if removal_view is not None:
                removal_view, removal_cluster, gate_state = self._align_blind_candidate(
                    removal_view, prototypes
                )
                removal_audio = removal_view.audio
                if gate_state is True and removal_cluster is not None:
                    covered_clusters.add(removal_cluster)
                elif gate_state is False:
                    crosstalk_fallbacks += 1
            residual = residual - removal_audio
            if candidate.cluster_id is None:
                candidate.cluster_id = next_cluster_id
                prototypes[next_cluster_id] = candidate.embedding
                next_cluster_id += 1
            # Once the frontend has selected distinct active streams, keep
            # them as separate hypotheses. Waveform/embedding duplicate
            # heuristics are for iterative VoxLock outputs; applying them here
            # merges reverberant speakers whose embeddings move close.
            candidates.append(candidate)
        if not candidates:
            return mixture.copy(), [], next_cluster_id, set(), 0, False
        return (
            residual,
            candidates,
            next_cluster_id,
            covered_clusters,
            crosstalk_fallbacks,
            False,
        )
