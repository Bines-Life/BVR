"""Blind residual peeling and diarization-anchored speech extraction."""

from __future__ import annotations

from ..audio import normalize_level, rms_dbfs
from ..separation import DiarizationSegment
from .context import _DecomposerContext
from .types import _ConventionalState, _SpeechCandidate


class SpeechPeelingMixin(_DecomposerContext):
    """Extract remaining speakers from residuals and diarization anchors."""

    def _residual_identity_supported(
        self, state: _ConventionalState, candidate: _SpeechCandidate
    ) -> bool:
        seeds = state.frontend_candidates
        if len(seeds) < 3:
            return True
        if not self._is_novel_residual_candidate(candidate.embedding, seeds):
            return False
        if (
            self.config.num_speakers > 0
            or state.estimated_target > len(seeds)
            or not self.config.enforce_extraction_consistency
        ):
            return True
        # Distortion in a residual can give one known voice a low cosine to
        # every seed. Require a repeatable voice before creating an extra ID.
        return self._stem_identity_views(candidate) is not None

    def _run_blind_peeling(self, state: _ConventionalState) -> None:
        cfg = self.config
        if not (
            self._extractor is not None
            and cfg.enable_blind_speaker_discovery
            and state.allow_voxlock_residual
        ):
            return
        pool_limit = cfg.max_speakers + 2
        # Search past rejected proposals while keeping their audio available
        # to downstream extraction and to the rendered background.
        search_residual = state.residual
        attempts = 0
        max_attempts = min(cfg.max_speakers + 2, 10)
        # Blind peeling proposes the dominant voice first. Match it to an
        # anonymous prototype and gate inconsistent regions before subtracting
        # it from the residual.
        while attempts < max_attempts and len(state.candidates) < pool_limit:
            attempts += 1
            residual_level = rms_dbfs(search_residual)
            if residual_level is None or residual_level < -48.0:
                break
            if not self._has_unresolved_speech(search_residual):
                break
            proposed = self._extractor.extract(search_residual, reference=None)
            candidate = self._analyze_candidate(proposed, "voxlock:blind_peel")
            if candidate is None:
                break
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, state.prototypes
            )
            if gated_ok is False:
                state.crosstalk_fallbacks += 1
            # Subtract only accepted candidate speech. Removing the raw proposal
            # would erase regions gated as another speaker's leakage and block
            # discovery on the next pass.
            search_residual = search_residual - candidate.audio
            if not self._residual_identity_supported(state, candidate):
                continue
            if gated_ok is True and matched_cluster is not None:
                state.covered_clusters.add(matched_cluster)
            state.residual = state.residual - candidate.audio
            state.next_cluster_id = self._store_blind_candidate(
                candidate,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )

        # Auto-enrollment only picks a loud window near the start. Re-seed from
        # the strongest unvisited residual VAD anchor to recover later or quieter
        # participants.
        tried_anchors: set[int] = set()
        while attempts < max_attempts and len(state.candidates) < pool_limit:
            normalized_residual = normalize_level(
                search_residual,
                target_rms_dbfs=self._engine_config.target_rms_dbfs,
                peak_ceiling_dbfs=self._engine_config.peak_ceiling_dbfs,
            )
            vad_segments = self._segmenter.segments(
                normalized_residual, self.sample_rate
            )
            options = [
                segment
                for segment in vad_segments
                if segment.end_sample > segment.start_sample
                and segment.start_sample not in tried_anchors
            ]
            if not options:
                break
            scored_options = [
                (
                    self._residual_anchor_score(normalized_residual, segment),
                    segment,
                )
                for segment in options
            ]
            anchor = max(scored_options, key=lambda item: item[0])[1]
            tried_anchors.add(anchor.start_sample)
            attempts += 1
            reference = self._build_reference(
                search_residual,
                [
                    DiarizationSegment(
                        start=anchor.start_sample / self.sample_rate,
                        end=anchor.end_sample / self.sample_rate,
                        speaker=0,
                    )
                ],
            )
            if reference is None:
                continue
            proposed = self._extractor.extract(search_residual, reference=reference)
            candidate = self._analyze_candidate(proposed, "voxlock:residual_anchor")
            if candidate is None:
                continue
            candidate, matched_cluster, gated_ok = self._align_blind_candidate(
                candidate, state.prototypes
            )
            if gated_ok is False:
                state.crosstalk_fallbacks += 1
            search_residual = search_residual - candidate.audio
            if not self._residual_identity_supported(state, candidate):
                continue
            if gated_ok is True and matched_cluster is not None:
                state.covered_clusters.add(matched_cluster)
            state.residual = state.residual - candidate.audio
            state.next_cluster_id = self._store_blind_candidate(
                candidate,
                state.candidates,
                state.prototypes,
                state.diarization_cluster_ids,
                state.next_cluster_id,
            )

    def _extract_diarization_candidates(self, state: _ConventionalState) -> None:
        if not (
            self._extractor is not None
            and state.diarization is not None
            and len(state.candidates) < state.target_count
            and (state.allow_voxlock_residual or state.prefer_diarization_extraction)
        ):
            return
        assert state.reference_diarization is not None
        cfg = self.config
        all_segments = list(state.reference_diarization.segments)
        for speaker, segments in sorted(
            state.reference_diarization.by_speaker().items(),
            key=lambda item: min(seg.start for seg in item[1]),
        ):
            if len(state.candidates) >= state.target_count:
                break
            if speaker in state.covered_clusters:
                continue
            solo = self._solo_segments(all_segments, speaker)
            if sum(item.duration for item in solo) < 0.5:
                continue
            reference = self._build_reference(state.residual, solo)
            if reference is None or (rms_dbfs(reference) or -120.0) < -50.0:
                continue
            proposed = self._extractor.extract(state.residual, reference=reference)
            candidate = self._analyze_candidate(
                proposed, f"diarization:{speaker}+voxlock"
            )
            if candidate is None:
                continue
            target = state.prototypes.get(speaker)
            if target is not None:
                rivals = [
                    vector
                    for item_id, vector in state.prototypes.items()
                    if item_id != speaker
                ]
                similarity, competitor, _margin = self._target_match(
                    candidate.embedding, target, rivals
                )
                candidate.cluster_id = speaker
                candidate.cluster_similarity = similarity
                candidate.competitor_similarity = competitor
                if not self._whole_track_matches(similarity):
                    state.mismatch_rejections += 1
                    continue
                gated = self._gate_candidate_regions(candidate, target, rivals)
                minimum_kept = max(
                    cfg.min_speaker_track_seconds,
                    0.55 * candidate.duration,
                )
                if gated is not None and gated.duration >= minimum_kept:
                    candidate = gated
                else:
                    state.crosstalk_fallbacks += 1
            else:
                candidate.cluster_id = speaker
            if len(
                state.frontend_candidates
            ) >= 3 and not self._is_novel_residual_candidate(
                candidate.embedding, state.frontend_candidates
            ):
                continue
            state.residual = state.residual - candidate.audio
            state.covered_clusters.add(speaker)
            duplicate = self._duplicate_index(candidate, state.candidates)
            if duplicate is None:
                state.candidates.append(candidate)
                continue
            existing = state.candidates[duplicate]
            if existing.cluster_id is None:
                candidate.cluster_id = speaker
            merged = self._merge_candidates(existing, candidate)
            if (
                existing.cluster_id is not None
                and existing.cluster_id not in state.diarization_cluster_ids
                and existing.cluster_id in state.prototypes
            ):
                state.prototypes[existing.cluster_id] = merged.embedding
            state.candidates[duplicate] = merged
