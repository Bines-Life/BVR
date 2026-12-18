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
    _cosine_distance,
    _normalize_embeddings,
    _weighted_silhouette,
    cluster_constrained_speaker_embeddings,
)
from ..timeline import (
    merge_intervals,
)
from .audio_ops import (
    _active_rms_dbfs,
    _fade_regions,
    _frame_activity_intervals,
)
from .constants import (
    _WINDOWED_ACTIVITY_ABSOLUTE_MARGIN_DB,
    _WINDOWED_ACTIVITY_FRAME_MS,
    _WINDOWED_ACTIVITY_GAP_SECONDS,
    _WINDOWED_ACTIVITY_HOP_MS,
    _WINDOWED_ACTIVITY_MIN_SECONDS,
    _WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
    _WINDOWED_DENSE_MAX_CANDIDATES,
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


def _interval_mask(
    sample_count: int,
    sample_rate: int,
    intervals: Sequence[tuple[float, float]],
) -> np.ndarray:
    mask = np.zeros(sample_count, dtype=bool)
    for start, end in intervals:
        first = max(0, min(sample_count, round(start * sample_rate)))
        last = max(first, min(sample_count, round(end * sample_rate)))
        if last > first:
            mask[first:last] = True
    return mask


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
            prepared: list[
                tuple[
                    np.ndarray,
                    float,
                    float,
                    tuple[tuple[float, float], ...],
                    np.ndarray,
                ]
            ] = []
            for stem in raw_stems:
                array = np.asarray(stem, dtype=np.float32).reshape(-1)
                if len(array) < len(segment):
                    array = np.pad(array, (0, len(segment) - len(array)))
                array = np.ascontiguousarray(array[: len(segment)])
                centered = remove_dc(array).astype(np.float64)
                active_intervals = _frame_activity_intervals(
                    centered,
                    sample_rate,
                    frame_ms=_WINDOWED_ACTIVITY_FRAME_MS,
                    hop_ms=_WINDOWED_ACTIVITY_HOP_MS,
                    relative_floor_db=_WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
                    absolute_floor_dbfs=None,
                    min_duration_seconds=_WINDOWED_ACTIVITY_MIN_SECONDS,
                    merge_gap_seconds=_WINDOWED_ACTIVITY_GAP_SECONDS,
                )
                if not active_intervals:
                    continue
                active_mask = _interval_mask(
                    len(segment), sample_rate, active_intervals
                )
                if not np.any(active_mask):
                    continue
                active_stem = centered[active_mask]
                active_mixture = mixture64[active_mask]
                stem_norm = float(np.linalg.norm(active_stem))
                active_mixture_norm = float(np.linalg.norm(active_mixture))
                if stem_norm <= 1e-12 or active_mixture_norm <= 1e-12:
                    continue
                signed_correlation = float(
                    np.dot(active_stem, active_mixture)
                    / (stem_norm * active_mixture_norm)
                )
                active_rms = float(
                    np.sqrt(np.mean(np.square(active_stem, dtype=np.float64)))
                )
                prepared.append(
                    (
                        array,
                        signed_correlation,
                        active_rms,
                        active_intervals,
                        active_mask,
                    )
                )
            accepted: list[
                tuple[
                    np.ndarray,
                    float,
                    float,
                    tuple[tuple[float, float], ...],
                    _SpeechCandidate,
                ]
            ] = []
            for (
                array,
                signed_correlation,
                active_rms,
                active_intervals,
                active_mask,
            ) in prepared:
                correlation = abs(signed_correlation)
                if correlation < _WINDOWED_MIN_STEM_CORRELATION:
                    continue
                window_score = correlation * active_rms
                # SepFormer output channels can carry either waveform sign.
                # Align every local stem to the mixture before embedding and
                # stitching; otherwise non-overlapping windows of the same
                # speaker can cancel when the final least-squares gain is
                # computed.
                if signed_correlation < 0.0:
                    array = -array
                active_audio = np.zeros_like(array, dtype=np.float32)
                active_audio[active_mask] = array[active_mask]
                candidate = self._analyze_separated_stem(
                    np.ascontiguousarray(array[active_mask], dtype=np.float32),
                    origin,
                )
                if candidate is None:
                    continue
                accepted.append(
                    (
                        active_audio,
                        active_rms,
                        window_score,
                        active_intervals,
                        candidate,
                    )
                )
            max_active_rms = max(
                (item[1] for item in accepted),
                default=0.0,
            )
            max_window_score = max(
                (item[2] for item in accepted),
                default=0.0,
            )
            if max_active_rms <= 1e-12 or max_window_score <= 1e-12:
                continue
            for (
                active_audio,
                active_rms,
                window_score,
                active_intervals,
                candidate,
            ) in accepted:
                if active_rms < _WINDOWED_MIN_STEM_RMS_RATIO * max_active_rms:
                    continue
                rows.append(
                    _WindowedSpeakerStem(
                        start_sample=start,
                        end_sample=end,
                        chunk_id=chunk_id,
                        audio=active_audio,
                        embedding=candidate.embedding,
                        score=window_score,
                        relative_score=window_score / max_window_score,
                        confidence=candidate.confidence,
                        active_intervals=active_intervals,
                        active_seconds=sum(
                            end_seconds - start_seconds
                            for start_seconds, end_seconds in active_intervals
                        ),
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
        point_silhouettes = clustered.point_silhouettes
        if len(point_silhouettes) != len(rows):
            point_silhouettes = tuple(-2.0 for _ in rows)
        cluster_rows: dict[int, list[int]] = {
            label: [] for label in range(clustered.num_speakers)
        }
        for index, label in enumerate(clustered.labels):
            cluster_rows[int(label)].append(index)

        kept_labels: list[int] = []
        short_clusters_dropped = 0
        for label, indices in cluster_rows.items():
            group_rows = [rows[index] for index in indices]
            cluster_active_intervals = merge_intervals(
                (
                    row.start_sample / sample_rate + start_seconds,
                    row.start_sample / sample_rate + end_seconds,
                )
                for row in group_rows
                for start_seconds, end_seconds in row.active_intervals
            )
            active_seconds = sum(end - start for start, end in cluster_active_intervals)
            if active_seconds < self.config.min_speaker_track_seconds:
                short_clusters_dropped += 1
                continue
            kept_labels.append(label)
        if not kept_labels:
            return [], float(clustered.silhouette)

        mixture64 = remove_dc(mixture).astype(np.float64)
        candidates: list[_SpeechCandidate] = []
        low_energy_clusters_dropped = 0
        for label in kept_labels:
            indices = cluster_rows[label]
            group = sorted(
                (rows[index] for index in indices),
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
                    existing_track = np.zeros_like(audio)
                    existing_track[mask] = stitched[span][mask] / existing_weight[mask]
                    left = remove_dc(audio[mask])
                    right = remove_dc(existing_track[mask])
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
            intervals = _frame_activity_intervals(
                scaled,
                sample_rate,
                frame_ms=_WINDOWED_ACTIVITY_FRAME_MS,
                hop_ms=_WINDOWED_ACTIVITY_HOP_MS,
                relative_floor_db=_WINDOWED_ACTIVITY_RELATIVE_FLOOR_DB,
                absolute_floor_dbfs=(
                    self.config.min_track_rms_dbfs
                    - _WINDOWED_ACTIVITY_ABSOLUTE_MARGIN_DB
                ),
                min_duration_seconds=_WINDOWED_ACTIVITY_MIN_SECONDS,
                merge_gap_seconds=_WINDOWED_ACTIVITY_GAP_SECONDS,
            )
            active_duration = sum(end - start for start, end in intervals)
            if active_duration < self.config.min_speaker_track_seconds:
                low_energy_clusters_dropped += 1
                continue
            active_level = _active_rms_dbfs(scaled, sample_rate, intervals)
            if active_level is None or active_level < self.config.min_track_rms_dbfs:
                low_energy_clusters_dropped += 1
                continue
            masked = _fade_regions(
                scaled,
                sample_rate,
                intervals,
                fade_ms=self.config.fade_ms,
            )
            total_row_active = sum(row.active_seconds for row in group)
            weighted_evidence = sum(
                row.relative_score * row.active_seconds for row in group
            ) / max(1e-9, total_row_active)
            clustered_silhouette = sum(
                float(point_silhouettes[index]) * rows[index].active_seconds
                for index in indices
            ) / max(1e-9, total_row_active)
            confidence = float(
                np.clip(
                    sum(row.confidence * row.active_seconds for row in group)
                    / max(1e-9, total_row_active),
                    0.0,
                    1.0,
                )
            )
            candidates.append(
                _SpeechCandidate(
                    audio=masked,
                    clips=tuple((start, end, confidence) for start, end in intervals),
                    embedding=l2_normalize(clustered.centroids[label]),
                    confidence=confidence,
                    origins=(origin,),
                    cluster_id=label,
                    window_evidence=float(weighted_evidence),
                    window_support=len({row.chunk_id for row in group}),
                    cluster_silhouette=float(clustered_silhouette),
                )
            )
        kept, pruning_counts = self._prune_windowed_candidates(
            candidates,
            mixture=mixture,
        )
        retained_source_labels = {
            int(candidate.cluster_id)
            for candidate in kept
            if candidate.cluster_id is not None
        }
        retained_rows = [
            index
            for index, label in enumerate(clustered.labels)
            if int(label) in retained_source_labels
        ]
        post_prune_silhouette = 0.0
        if len(retained_source_labels) >= 2 and len(retained_rows) >= 2:
            remapped = {
                label: position
                for position, label in enumerate(sorted(retained_source_labels))
            }
            normalized_rows, row_weights = _normalize_embeddings(
                np.stack([rows[index].embedding for index in retained_rows]),
                np.asarray(
                    [max(rows[index].active_seconds, 1e-3) for index in retained_rows],
                    dtype=np.float64,
                ),
            )
            silhouette, _ = _weighted_silhouette(
                _cosine_distance(normalized_rows),
                np.asarray(
                    [remapped[int(clustered.labels[index])] for index in retained_rows],
                    dtype=np.int64,
                ),
                row_weights,
            )
            post_prune_silhouette = float(silhouette)
        diagnostics: list[str] = []
        for name, count in (
            ("windowed_short_clusters_dropped", short_clusters_dropped),
            ("windowed_low_energy_clusters_dropped", low_energy_clusters_dropped),
            (
                "windowed_duplicate_clusters_dropped",
                pruning_counts["duplicate_dropped"],
            ),
            (
                "windowed_duplicate_clusters_merged",
                pruning_counts["duplicate_merged"],
            ),
            (
                "windowed_redundant_clusters_dropped",
                pruning_counts["redundant_dropped"],
            ),
        ):
            if count:
                diagnostics.append(f"{name}:{count}")
        for cluster_id, candidate in enumerate(kept):
            candidate.cluster_id = cluster_id
            candidate.window_diagnostics = tuple(diagnostics)
        return kept, post_prune_silhouette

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
