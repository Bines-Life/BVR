"""Diarization prototypes, candidate embeddings, and identity mapping."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..audio import (
    normalize_level,
    rms_dbfs,
)
from ..embedding import (
    extract_windows,
    l2_normalize,
    weighted_aggregate,
)
from ..errors import BvrError
from ..gallery import GallerySearchSnapshot, decide_match
from ..separation import (
    DiarizationResult,
    DiarizationSegment,
)
from ..speaker_clustering import (
    PrototypeMatch,
    match_to_prototypes,
)
from ..timeline import (
    merge_intervals,
)
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .types import (
    _SpeechCandidate,
)


class PrototypeMixin(_DecomposerContext):
    """Diarization prototypes, candidate embeddings, and identity mapping."""

    def _speech_probability(self, audio: np.ndarray) -> float:
        if self._semantic is None:
            return 1.0
        return self._semantic.assess(audio, self.sample_rate).speech_probability

    def _embed_track(
        self, audio: np.ndarray, intervals: Sequence[tuple[float, float]]
    ) -> np.ndarray:
        embeddings = []
        weights = []
        normalized = normalize_level(
            audio,
            target_rms_dbfs=self._engine_config.target_rms_dbfs,
            peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
        )
        merged = merge_intervals(intervals)
        covered_samples = sum(
            max(
                0,
                min(len(audio), round(end * self.sample_rate))
                - max(0, round(start * self.sample_rate)),
            )
            for start, end in merged
        )
        speech_ratio = covered_samples / len(audio) if len(audio) else 0.0
        if (
            self._engine_config.use_full_context_embedding
            and len(audio)
            <= round(self._engine_config.full_context_max_seconds * self.sample_rate)
            and speech_ratio >= self._engine_config.min_full_context_speech_ratio
        ):
            return self._embedder.embed(normalized, self.sample_rate)
        for start, end in merged:
            first = max(0, min(len(audio), round(start * self.sample_rate)))
            last = max(first, min(len(audio), round(end * self.sample_rate)))
            if last <= first:
                continue
            windows = extract_windows(
                self._embedder, normalized[first:last], self._engine_config
            )
            for window in windows:
                embeddings.append(window.embedding)
                weights.append(window.weight)
        if not embeddings:
            raise BvrError("无法从人声片段提取声纹")
        return weighted_aggregate(embeddings, weights)

    def _build_reference(
        self,
        mixture: np.ndarray,
        segments: Sequence[DiarizationSegment],
    ) -> np.ndarray | None:
        chunks = []
        remaining = int(self.config.reference_seconds * self.sample_rate)
        for segment in sorted(segments, key=lambda item: item.duration, reverse=True):
            first = max(0, round(segment.start * self.sample_rate))
            last = min(len(mixture), round(segment.end * self.sample_rate))
            take = min(remaining, last - first)
            if take <= 0:
                continue
            chunks.append(mixture[first : first + take])
            remaining -= take
            if remaining <= 0:
                break
        if not chunks:
            return None
        reference = np.concatenate(chunks).astype(np.float32)
        minimum = int(3.0 * self.sample_rate)
        if len(reference) < minimum:
            reference = np.tile(reference, int(np.ceil(minimum / len(reference))))[
                :minimum
            ]
        return np.ascontiguousarray(reference, dtype=np.float32)

    @staticmethod
    def _solo_segments(
        segments: Sequence[DiarizationSegment], speaker: int
    ) -> list[DiarizationSegment]:
        blockers = [
            (segment.start, segment.end)
            for segment in segments
            if segment.speaker != speaker
        ]
        solo: list[DiarizationSegment] = []
        for segment in segments:
            if segment.speaker != speaker:
                continue
            pieces = [(segment.start, segment.end)]
            for block_start, block_end in blockers:
                next_pieces: list[tuple[float, float]] = []
                for start, end in pieces:
                    if block_end <= start or block_start >= end:
                        next_pieces.append((start, end))
                        continue
                    if block_start > start:
                        next_pieces.append((start, block_start))
                    if block_end < end:
                        next_pieces.append((block_end, end))
                pieces = next_pieces
            solo.extend(
                DiarizationSegment(start, end, speaker)
                for start, end in pieces
                if end - start >= 0.25
            )
        return solo

    def _diarization_prototypes(
        self, mixture: np.ndarray, diarization: DiarizationResult
    ) -> dict[int, np.ndarray]:
        by_speaker = diarization.by_speaker()
        segments = diarization.segments
        prototypes: dict[int, np.ndarray] = {}
        for speaker, rows in sorted(
            by_speaker.items(),
            key=lambda item: min(segment.start for segment in item[1]),
        ):
            solo = self._solo_segments(segments, speaker)
            if sum(item.duration for item in solo) < 0.5:
                continue
            reference = self._build_reference(mixture, solo)
            if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                continue
            normalized = normalize_level(
                reference,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            try:
                prototypes[int(speaker)] = self._embedder.embed(
                    normalized, self.sample_rate
                )
            except (BvrError, ValueError):
                continue
        return prototypes

    @staticmethod
    def _extraction_diarization(
        diarization: DiarizationResult | None,
    ) -> DiarizationResult | None:
        if diarization is None or not diarization.reliable_segments:
            return diarization
        # Reassigned short slots improve the diarization timeline, but must not
        # rewrite the higher-quality anchors used to extract tracks.
        return DiarizationResult(
            segments=diarization.reliable_segments,
            num_speakers=diarization.num_speakers,
            cluster_centroids=diarization.cluster_centroids,
            clustering=diarization.clustering,
            reliable_segments=diarization.reliable_segments,
            raw_segments=diarization.raw_segments,
        )

    @staticmethod
    def _match_prototypes(
        embedding: np.ndarray, prototypes: dict[int, np.ndarray]
    ) -> tuple[int, PrototypeMatch, int | None] | None:
        if not prototypes:
            return None
        cluster_ids = sorted(prototypes)
        match = match_to_prototypes(
            embedding, [prototypes[cluster_id] for cluster_id in cluster_ids]
        )
        if match is None:
            return None
        cluster_id = cluster_ids[match.index]
        competitor_id = (
            cluster_ids[match.competitor_index]
            if match.competitor_index is not None
            else None
        )
        return cluster_id, match, competitor_id

    def _match_passes_consistency(
        self, similarity: float, margin: float | None
    ) -> bool:
        if not self.config.enforce_extraction_consistency:
            return True
        if similarity < self.config.extraction_consistency_threshold:
            return False
        return not (
            margin is not None and margin < self.config.extraction_consistency_margin
        )

    def _whole_track_matches(self, similarity: float) -> bool:
        if not self.config.enforce_extraction_consistency:
            return True
        return similarity >= self.config.extraction_consistency_threshold

    def _target_match(
        self,
        embedding: np.ndarray,
        target: np.ndarray,
        rivals: Sequence[np.ndarray],
    ) -> tuple[float, float | None, float | None]:
        vector = l2_normalize(embedding)
        similarity = float(np.dot(vector, l2_normalize(target)))
        if not rivals:
            return similarity, None, None
        normalized_rivals = [l2_normalize(item) for item in rivals]
        rival_similarity = max(
            float(np.dot(vector, rival)) for rival in normalized_rivals
        )
        return similarity, rival_similarity, similarity - rival_similarity

    def _stem_identity_views(self, candidate: _SpeechCandidate) -> np.ndarray | None:
        """Compare separate speech samples, independent of intervening silence."""
        rate = self.sample_rate
        spans = merge_intervals((start, end) for start, end, _ in candidate.clips)
        pieces = [
            candidate.audio[max(0, round(start * rate)) : max(0, round(end * rate))]
            for start, end in spans
        ]
        count = min(3 * rate, sum(len(piece) for piece in pieces) // 2)
        cfg = self._engine_config
        if count < round(cfg.min_speech_seconds * rate):
            return None
        views = []
        for tail in (False, True):
            excerpt_parts = []
            remaining = count
            for piece in reversed(pieces) if tail else pieces:
                take = min(remaining, len(piece))
                excerpt_parts.append(
                    piece[len(piece) - take :] if tail else piece[:take]
                )
                remaining -= take
                if not remaining:
                    break
            excerpt = np.concatenate(excerpt_parts[::-1] if tail else excerpt_parts)
            speech = normalize_level(
                excerpt,
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            try:
                views.append(l2_normalize(self._embedder.embed(speech, rate)))
            except (BvrError, RuntimeError, ValueError):
                return None
        vectors = np.stack(views)
        if float(vectors[0] @ vectors[1]) < cfg.match_threshold:
            return None
        return vectors

    def _track_identity_embedding(
        self, candidate: _SpeechCandidate
    ) -> np.ndarray | None:
        """Use the audio that will actually be exported, in the gallery's space."""
        cfg = self._identity_config
        same_model = self._identity_embedder is self._embedder
        if same_model and (
            not cfg.use_full_context_embedding or cfg.legacy_raw_context
        ):
            return candidate.embedding
        intervals = merge_intervals((s, e) for s, e, _ in candidate.clips)
        pieces = []
        if candidate.identity_needs_vad:
            # Continuous estimates include silence and separation artifacts
            # outside speech. Their rendering clip covers the whole project.
            normalized = normalize_level(
                candidate.audio,
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            for segment in self._segmenter.segments(normalized, self.sample_rate):
                pieces.append(
                    candidate.audio[segment.start_sample : segment.end_sample]
                )
        else:
            for start, end in intervals:
                first = max(0, round(start * self.sample_rate))
                last = min(len(candidate.audio), round(end * self.sample_rate))
                if last > first:
                    pieces.append(candidate.audio[first:last])
        count = sum(len(piece) for piece in pieces)
        if count < round(cfg.min_speech_seconds * self.sample_rate):
            return (
                candidate.embedding
                if same_model and count and not candidate.identity_needs_vad
                else None
            )
        if cfg.use_full_context_embedding and count <= round(
            cfg.full_context_max_seconds * self.sample_rate
        ):
            speech = normalize_level(
                np.concatenate(pieces),
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            )
            return self._identity_embedder.embed(speech, self.sample_rate)
        # Long recordings and window-only galleries retain the individual
        # clip boundaries. Do not put two unrelated clip edges in one window.
        windows = [
            win
            for piece in pieces
            for win in extract_windows(self._identity_embedder, piece, cfg)
        ]
        return weighted_aggregate(
            [win.embedding for win in windows], [win.weight for win in windows]
        )

    def _assign_known_identities(
        self,
        candidates: list[_SpeechCandidate],
        *,
        snapshot: GallerySearchSnapshot | None = None,
    ) -> list[str]:
        gallery = snapshot if snapshot is not None else self._gallery
        if gallery is None:
            return []
        claims: dict[str, list[tuple[float, str, _SpeechCandidate]]] = {}
        unavailable = 0
        for candidate in candidates:
            candidate.speaker_id = candidate.display_name = None
            candidate.identity_score = None
            candidate.identity_model = None
            candidate.identity_ambiguous = False
            if not candidate.embedding.size:
                continue
            try:
                embedding = self._track_identity_embedding(candidate)
            except (BvrError, RuntimeError, ValueError):
                embedding = None
            if embedding is None:
                unavailable += 1
                continue
            rows = gallery.search(embedding, top_k=2)
            candidate.identity_model = self._identity_config.embedding_model
            decision = decide_match(rows, self._identity_config)
            if decision.status is RecognitionStatus.IDENTIFIED:
                top = rows[0]
                claims.setdefault(top["speaker_id"], []).append(
                    (float(top["score"]), top["display_name"], candidate)
                )
            elif decision.status is RecognitionStatus.AMBIGUOUS:
                candidate.identity_ambiguous = True

        # Anonymous separation has already finished. Resolve competing names
        # without discarding any audio or changing the cluster assignments.
        for speaker_id, matches in claims.items():
            matches.sort(key=lambda item: item[0], reverse=True)
            score, name, best = matches[0]
            if len(matches) == 1 or (
                score > matches[1][0]
                and score - matches[1][0] >= self._identity_config.match_margin
            ):
                best.speaker_id = speaker_id
                best.display_name = name
                best.identity_score = score
                matches = matches[1:]
            for _, _, candidate in matches:
                candidate.identity_ambiguous = True
        ambiguous = sum(candidate.identity_ambiguous for candidate in candidates)
        warnings = [f"ambiguous_speaker_identities:{ambiguous}"] if ambiguous else []
        if unavailable:
            warnings.append(f"track_identity_embedding_unavailable:{unavailable}")
        return warnings
