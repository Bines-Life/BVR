"""Metadata assembly for a rendered decomposition project."""

from __future__ import annotations

from ..timeline import Track, TrackKind
from .context import _DecomposerContext
from .types import _MusicFirstState, _SpeechCandidate


class ProjectMetadataMixin(_DecomposerContext):
    """Assemble the public timeline metadata from actual runtime collaborators."""

    def _build_project_metadata(
        self,
        tracks: list[Track],
        candidates: list[_SpeechCandidate],
        music_first: _MusicFirstState | None,
        gain: float,
    ) -> dict[str, object]:
        cfg = self.config
        route = "conventional"
        if music_first is not None:
            route = f"music_first:{music_first.route}"
        elif any(
            origin.startswith("sepformer:gallery_")
            for c in candidates
            for origin in c.origins
        ):
            route = "gallery_guided"
        return {
            "analysis_sample_rate": self.sample_rate,
            "max_speakers": cfg.max_speakers,
            "speaker_count_estimated": cfg.num_speakers == -1,
            "speakers_extracted": len(candidates),
            "separation_route": route,
            "music_first_reconstruction_error": (
                round(music_first.reconstruction_error, 6)
                if music_first is not None
                else None
            ),
            "music_first_speech_turns": (
                music_first.speech_turns if music_first is not None else None
            ),
            "music_first_vocal_music_intervals": (
                [list(interval) for interval in music_first.vocal_music_intervals]
                if music_first is not None
                else []
            ),
            "music_first_unclassified_intervals": (
                [list(interval) for interval in music_first.unclassified_intervals]
                if music_first is not None
                else []
            ),
            "music_first_speaker_similarity": (
                cfg.music_first_speaker_similarity if music_first is not None else None
            ),
            "music_first_overlap_residual_ratio": (
                round(music_first.overlap_residual_ratio, 6)
                if music_first is not None
                and music_first.overlap_residual_ratio is not None
                else None
            ),
            "music_first_unresolved_overlap": (
                music_first.unresolved_overlap if music_first is not None else False
            ),
            "music_first_conservative_embedding_groups": (
                music_first.conservative_embedding_fallbacks
                if music_first is not None
                else 0
            ),
            "blind_speaker_separation_enabled": self._blind_separator is not None,
            "blind_speaker_separation_model": (
                "sepformer-libri3mix" if self._blind_separator is not None else None
            ),
            "continuous_sepformer_stems": cfg.continuous_sepformer_stems,
            "background_separated": any(
                track.kind is TrackKind.BACKGROUND for track in tracks
            ),
            "normalization_gain": round(gain, 8),
            "diarization_enabled": self._diarizer is not None,
            "diarization_embedding": (
                cfg.diarization_embedding if self._diarizer is not None else None
            ),
            "diarization_cluster_threshold": (
                cfg.cluster_threshold if self._diarizer is not None else None
            ),
            "speaker_count_mode": (
                cfg.speaker_count_mode if self._diarizer is not None else None
            ),
            "min_speaker_eigengap": (
                cfg.min_speaker_eigengap if self._diarizer is not None else None
            ),
            "diarization_boundary_padding_seconds": (
                cfg.diarization_boundary_padding_seconds
                if self._diarizer is not None
                else None
            ),
            "extraction_consistency_enabled": cfg.enforce_extraction_consistency,
            "crosstalk_gating_enabled": cfg.enable_crosstalk_gating,
            "crosstalk_gated_seconds": round(
                sum(candidate.crosstalk_gated_seconds for candidate in candidates),
                3,
            ),
            "voiceprint_model": cfg.voiceprint_model,
            "gallery_guided_requested": cfg.gallery_guided,
            "gallery_recursive_separation": any(
                origin
                in (
                    "sepformer:gallery_recursive",
                    "sepformer:gallery_rate_recursive",
                    "sepformer:gallery_anchor_group",
                )
                for c in candidates
                for origin in c.origins
            ),
            "gallery_local_reference": any(
                "gallery:local_reference" in c.origins for c in candidates
            ),
            "gallery_model": self._identity_config.embedding_model
            if self._gallery is not None
            else None,
        }
