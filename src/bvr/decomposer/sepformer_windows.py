"""Windowed SepFormer separation and multi-scale result selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.signal.windows import tukey

from ..audio import (
    remove_dc,
)
from ..embedding import (
    l2_normalize,
)
from ..speaker_clustering import (
    cluster_constrained_speaker_embeddings,
)
from ..timeline import (
    merge_intervals,
)
from .constants import (
    _WINDOWED_DENSE_MAX_CANDIDATES,
    _WINDOWED_MIN_CLUSTER_SCORE,
    _WINDOWED_MIN_REPLACEMENT_SILHOUETTE,
    _WINDOWED_MIN_STEM_CORRELATION,
    _WINDOWED_MIN_STEM_RMS_RATIO,
    _WINDOWED_MIN_TAIL_ADVANCE_SECONDS,
    _WINDOWED_RECALL_WEIGHT,
    _WINDOWED_SEPARATION_HOP_SECONDS,
    _WINDOWED_SEPARATION_WINDOW_SECONDS,
    _WINDOWED_WEIGHT_POWER,
)
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
    _WindowedSpeakerStem,
)


class SepFormerWindowMixin(_DecomposerContext):
    """Windowed SepFormer separation and multi-scale result selection."""

    def _separate_speakers_in_windows(
        self,
        mixture: np.ndarray,
        *,
        window_seconds: float = _WINDOWED_SEPARATION_WINDOW_SECONDS,
        hop_seconds: float = _WINDOWED_SEPARATION_HOP_SECONDS,
    ) -> tuple[list[_SpeechCandidate], float]:
        """Separate long recordings window by window and stitch global tracks."""
        if self._blind_separator is None or window_seconds <= 0.0 or hop_seconds <= 0.0:
            return [], 0.0
        sample_rate = self.sample_rate
        window_samples = round(window_seconds * sample_rate)
        hop_samples = round(hop_seconds * sample_rate)
        total_samples = len(mixture)
        if total_samples <= window_samples:
            return [], 0.0

        starts: list[int] = []
        for raw_start in range(0, total_samples, hop_samples):
            start = (
                raw_start
                if raw_start + window_samples <= total_samples
                else max(0, total_samples - window_samples)
            )
            minimum_tail_advance = round(
                _WINDOWED_MIN_TAIL_ADVANCE_SECONDS * sample_rate
            )
            if (
                window_seconds == _WINDOWED_SEPARATION_WINDOW_SECONDS
                and start == total_samples - window_samples
                and len(starts) >= 4
                and start - starts[-1] < minimum_tail_advance
            ):
                # A shifted final window that starts very close to the previous
                # window mostly repeats the same audio. Keep the aligned tail
                # window, but replace its redundant predecessor so near-identical
                # local stems do not become extra global speakers. Require four
                # earlier windows so short recordings keep every bridging view.
                starts[-1] = start
            elif start not in starts:
                starts.append(start)
        if len(starts) < 2:
            return [], 0.0

        origin = "sepformer:windowed_3mix"
        rows: list[_WindowedSpeakerStem] = []
        for chunk_id, start in enumerate(starts):
            end = min(total_samples, start + window_samples)
            segment = mixture[start:end]
            raw_stems = self._blind_separator.separate(segment)
            mixture64 = remove_dc(segment).astype(np.float64)
            mixture_norm = float(np.linalg.norm(mixture64))
            if mixture_norm <= 1e-12:
                continue
            rms_values: list[float] = []
            signed_correlations: list[float] = []
            for stem in raw_stems:
                centered = remove_dc(stem).astype(np.float64)
                rms_values.append(float(np.sqrt(np.mean(centered * centered))))
                signed_correlations.append(
                    float(np.dot(centered, mixture64))
                    / max(
                        1e-12,
                        float(np.linalg.norm(centered)) * mixture_norm,
                    )
                )
            max_rms = max(rms_values, default=0.0)
            for stem, signed_correlation, rms in zip(
                raw_stems, signed_correlations, rms_values
            ):
                correlation = abs(signed_correlation)
                if (
                    correlation < _WINDOWED_MIN_STEM_CORRELATION
                    or rms < _WINDOWED_MIN_STEM_RMS_RATIO * max_rms
                ):
                    continue
                array = np.asarray(stem, dtype=np.float32).reshape(-1)
                if len(array) < len(segment):
                    array = np.pad(array, (0, len(segment) - len(array)))
                array = np.ascontiguousarray(array[: len(segment)])
                # SepFormer output channels can carry either waveform sign.
                # Align every local stem to the mixture before embedding and
                # stitching; otherwise non-overlapping windows of the same
                # speaker can cancel when the final least-squares gain is
                # computed.
                if signed_correlation < 0.0:
                    array = -array
                candidate = self._analyze_separated_stem(array, origin)
                if candidate is None:
                    continue
                rows.append(
                    _WindowedSpeakerStem(
                        start_sample=start,
                        end_sample=end,
                        chunk_id=chunk_id,
                        audio=array,
                        embedding=candidate.embedding,
                        score=correlation * rms,
                        confidence=candidate.confidence,
                    )
                )

        if len(rows) < 2:
            return [], 0.0
        clustered = cluster_constrained_speaker_embeddings(
            np.stack([row.embedding for row in rows]),
            groups=[row.chunk_id for row in rows],
            weights=np.asarray(
                [row.end_sample - row.start_sample for row in rows],
                dtype=np.float64,
            ),
            max_speakers=self.config.max_speakers,
        )
        cluster_scores = {
            label: sum(
                row.score
                for row, assigned in zip(rows, clustered.labels)
                if assigned == label
            )
            for label in range(clustered.num_speakers)
        }
        kept_labels = [
            label
            for label, score in cluster_scores.items()
            if score >= _WINDOWED_MIN_CLUSTER_SCORE
        ]
        if not kept_labels:
            return [], float(clustered.silhouette)

        mixture64 = remove_dc(mixture).astype(np.float64)
        candidates: list[_SpeechCandidate] = []
        for label in kept_labels:
            group = sorted(
                (
                    row
                    for row, assigned in zip(rows, clustered.labels)
                    if assigned == label
                ),
                key=lambda row: row.start_sample,
            )
            max_score = max(max(row.score, 1e-4) for row in group)
            stitched = np.zeros(total_samples, dtype=np.float64)
            weight_sum = np.zeros(total_samples, dtype=np.float64)
            for row in group:
                audio = row.audio.astype(np.float64).copy()
                span = slice(row.start_sample, row.end_sample)
                existing_weight = weight_sum[span]
                mask = existing_weight > 0.0
                if int(np.count_nonzero(mask)) > round(0.5 * sample_rate):
                    existing = np.zeros_like(audio)
                    existing[mask] = stitched[span][mask] / existing_weight[mask]
                    left = remove_dc(audio[mask])
                    right = remove_dc(existing[mask])
                    if float(np.dot(left, right)) < 0.0:
                        audio = -audio
                relative = max(row.score, 1e-4) / max_score
                taper = tukey(len(audio), 0.15)
                weight = taper * (relative**_WINDOWED_WEIGHT_POWER)
                stitched[span] += audio * weight
                weight_sum[span] += weight
            track = np.divide(
                stitched,
                weight_sum,
                out=np.zeros_like(stitched),
                where=weight_sum > 1e-9,
            )
            energy = float(np.dot(track, track))
            if energy <= 1e-12:
                continue
            coefficient = float(np.dot(track, mixture64) / energy)
            if abs(coefficient) <= 1e-8:
                continue
            scaled = (track * coefficient).astype(np.float32)
            intervals = merge_intervals(
                (
                    row.start_sample / sample_rate,
                    row.end_sample / sample_rate,
                )
                for row in group
            )
            confidence = float(
                np.clip(np.mean([row.confidence for row in group]), 0.0, 1.0)
            )
            candidates.append(
                _SpeechCandidate(
                    audio=scaled,
                    clips=tuple((start, end, confidence) for start, end in intervals),
                    embedding=l2_normalize(clustered.centroids[label]),
                    confidence=confidence,
                    origins=(origin,),
                    cluster_id=len(candidates),
                )
            )
        return candidates, float(clustered.silhouette)

    @staticmethod
    def _should_use_windowed_separation(
        *,
        full_count: int,
        windowed_count: int,
        diarization_count: int,
        residual_ratio: float,
        windowed_silhouette: float,
    ) -> bool:
        if full_count <= 2 and diarization_count <= 2:
            return False
        if residual_ratio <= 0.12:
            return False
        if windowed_count > full_count:
            return windowed_silhouette >= _WINDOWED_MIN_REPLACEMENT_SILHOUETTE
        return windowed_silhouette >= 0.65

    @staticmethod
    def _select_windowed_result(
        results: Sequence[tuple[list[_SpeechCandidate], float]],
        *,
        max_speakers: int,
    ) -> tuple[list[_SpeechCandidate], float]:
        if not results:
            return [], 0.0
        denominator = max(1, max_speakers)

        def rank(
            item: tuple[list[_SpeechCandidate], float],
        ) -> tuple[float, float, int]:
            count = len(item[0])
            silhouette = item[1]
            recall_evidence = min(
                1.0,
                max(
                    0.0,
                    silhouette / _WINDOWED_MIN_REPLACEMENT_SILHOUETTE,
                ),
            )
            return (
                silhouette
                + _WINDOWED_RECALL_WEIGHT * count / denominator * recall_evidence,
                silhouette,
                count,
            )

        return max(results, key=rank)

    @staticmethod
    def _should_retry_short_windows(
        candidate_count: int,
        silhouette: float,
        max_speakers: int,
    ) -> bool:
        return silhouette < 0.5 and candidate_count < min(max_speakers, 7)

    @staticmethod
    def _should_try_dense_overlap_window(
        candidate_counts: Sequence[int],
    ) -> bool:
        return bool(candidate_counts) and max(candidate_counts) <= (
            _WINDOWED_DENSE_MAX_CANDIDATES
        )
