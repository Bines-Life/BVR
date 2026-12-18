"""Chunk-slot construction, speaker embeddings, and count-aware clustering."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..embedding import l2_normalize
from ..speaker_clustering import cluster_speaker_embeddings
from .state import _AdaptiveState
from .types import _ChunkSlot, _EmbeddedSlot


class _AdaptiveSlotMixin(_AdaptiveState):
    @staticmethod
    def _active_spans(
        active: np.ndarray,
        *,
        offset: int,
        window_size: int,
        sample_count: int,
    ) -> tuple[tuple[int, int], ...]:
        frame_count = len(active)
        if frame_count == 0:
            return ()
        spans: list[tuple[int, int]] = []
        is_active = False
        start_frame = 0
        for frame_index, value in enumerate(active.tolist()):
            if value and not is_active:
                is_active = True
                start_frame = frame_index
            elif not value and is_active:
                is_active = False
                start_sample = max(
                    0,
                    int(start_frame / frame_count * window_size) + offset,
                )
                end_sample = min(
                    sample_count,
                    int(frame_index / frame_count * window_size) + offset,
                )
                if end_sample > start_sample:
                    spans.append((start_sample, end_sample))
        if is_active:
            start_sample = max(
                0,
                int(start_frame / frame_count * window_size) + offset,
            )
            end_sample = min(sample_count, window_size + offset)
            if end_sample > start_sample:
                spans.append((start_sample, end_sample))
        return tuple(spans)

    def _build_slots(
        self, raw_labels: np.ndarray, sample_count: int
    ) -> list[_ChunkSlot]:
        slots: list[_ChunkSlot] = []
        for chunk_index, labels in enumerate(raw_labels):
            frame_count = labels.shape[0]
            if frame_count == 0:
                continue
            offset = chunk_index * self.window_shift
            active_counts = labels.sum(axis=1)
            for slot in range(self.local_speaker_slots):
                active = labels[:, slot]
                if int(np.sum(active)) < 10:
                    continue
                spans = self._active_spans(
                    active,
                    offset=offset,
                    window_size=self.window_size,
                    sample_count=sample_count,
                )
                if not spans:
                    continue
                solo_active = active & (active_counts == 1)
                solo_spans = self._active_spans(
                    solo_active,
                    offset=offset,
                    window_size=self.window_size,
                    sample_count=sample_count,
                )
                active_samples = sum(end - start for start, end in spans)
                solo_samples = sum(end - start for start, end in solo_spans)
                slots.append(
                    _ChunkSlot(
                        chunk=chunk_index,
                        slot=slot,
                        spans=spans,
                        active_samples=active_samples,
                        solo_spans=solo_spans,
                        solo_samples=solo_samples,
                        overlap_only=solo_samples == 0,
                    )
                )
        return slots

    def _embed_slots(
        self, audio: np.ndarray, slots: list[_ChunkSlot]
    ) -> list[_EmbeddedSlot]:
        embedded: list[_EmbeddedSlot] = []
        sample_count = len(audio)
        for slot in slots:
            stream = self._embedder.create_stream()
            evidence_spans = slot.solo_spans if slot.solo_spans else slot.spans
            for start, end in evidence_spans:
                clipped_end = min(end, sample_count)
                if clipped_end <= start:
                    continue
                chunk = np.ascontiguousarray(audio[start:clipped_end], dtype=np.float32)
                stream.accept_waveform(float(self.sample_rate), chunk)
            stream.input_finished()
            if not self._embedder.is_ready(stream):
                continue
            vector = np.asarray(self._embedder.compute(stream), dtype=np.float32)
            norm = (
                float(np.linalg.norm(vector.astype(np.float64)))
                if vector.ndim == 1
                else float("nan")
            )
            if (
                vector.shape != (self.embedding_dim,)
                or not np.all(np.isfinite(vector))
                or not np.isfinite(norm)
                or norm <= 1e-12
                # Reject numerically saturated model outputs rather than
                # letting an all-max float32 vector distort the clustering.
                or norm > 1e6
            ):
                continue
            embedded.append(_EmbeddedSlot(slot=slot, embedding=vector))
        return embedded

    def _cluster_slots(self, embedded: list[_EmbeddedSlot]):
        min_solo_samples = getattr(
            self,
            "min_solo_evidence_samples",
            round(self.min_solo_evidence_seconds * self.sample_rate),
        )
        selected_indices: list[int] = []
        weights: list[float] = []
        for index, item in enumerate(embedded):
            slot = item.slot
            if slot.overlap_only:
                selected_indices.append(index)
                weights.append(
                    max(1, slot.active_samples) * self.overlap_embedding_weight
                )
                continue
            solo_samples = max(1, slot.solo_samples or slot.active_samples)
            if solo_samples >= min_solo_samples:
                selected_indices.append(index)
                weights.append(float(solo_samples))
        if not selected_indices:
            # Very short recordings still need a one-speaker fallback. Prefer the
            # longest solo evidence instead of dropping every slot.
            best = max(
                range(len(embedded)),
                key=lambda index: max(
                    1,
                    embedded[index].slot.solo_samples
                    or embedded[index].slot.active_samples,
                ),
            )
            slot = embedded[best].slot
            selected_indices.append(best)
            weights.append(
                max(1, slot.solo_samples or slot.active_samples)
                * (self.overlap_embedding_weight if slot.overlap_only else 1.0)
            )

        vectors = np.stack(
            [embedded[index].embedding for index in selected_indices]
        ).astype(np.float32, copy=False)
        clustered = cluster_speaker_embeddings(
            vectors,
            weights=np.asarray(weights, dtype=np.float64),
            max_speakers=self.max_speakers,
            min_silhouette=0.05,
            count_mode="spectral",
            min_eigengap=self.min_speaker_eigengap,
            min_cluster_weight_ratio=self.min_cluster_weight_ratio,
            complexity_penalty=0.75,
        )
        assignments = np.full(len(embedded), -1, dtype=np.int64)
        silhouettes = np.full(len(embedded), -2.0, dtype=np.float64)
        selected = np.asarray(selected_indices, dtype=np.int64)
        assignments[selected] = np.asarray(clustered.labels, dtype=np.int64)
        silhouettes[selected] = np.asarray(
            clustered.point_silhouettes, dtype=np.float64
        )

        # VBx-style reassignment: short slots do not decide the speaker count,
        # but they still belong to the recording and should be attached to a
        # reliable centroid instead of disappearing from the timeline.
        unselected = np.flatnonzero(assignments < 0)
        if len(unselected) and clustered.num_speakers > 0:
            centroids = np.stack(
                [l2_normalize(centroid) for centroid in clustered.centroids]
            )
            by_chunk: dict[int, list[int]] = {}
            for index in range(len(embedded)):
                by_chunk.setdefault(embedded[index].slot.chunk, []).append(index)
            for positions in by_chunk.values():
                unassigned = [index for index in positions if assignments[index] < 0]
                if not unassigned:
                    continue
                used = {
                    int(assignments[index])
                    for index in positions
                    if assignments[index] >= 0
                }
                available = [
                    cluster
                    for cluster in range(clustered.num_speakers)
                    if cluster not in used
                ]
                if not available:
                    available = list(range(clustered.num_speakers))
                local = np.stack(
                    [l2_normalize(embedded[index].embedding) for index in unassigned]
                )
                candidates = centroids[available]
                similarities = local @ candidates.T
                rows, columns = linear_sum_assignment(-similarities)
                for row, column in zip(rows, columns):
                    assignments[unassigned[int(row)]] = available[int(column)]
                for row, index in enumerate(unassigned):
                    if assignments[index] < 0:
                        assignments[index] = available[
                            int(np.argmax(similarities[row]))
                        ]
            silhouettes[unselected] = -3.0

        return clustered, assignments, silhouettes, len(selected_indices)
