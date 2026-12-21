"""Public decomposition configuration."""

from __future__ import annotations

from dataclasses import dataclass

from ..speaker_clustering import SPEAKER_COUNT_MODES
from .constants import _MUSIC_FIRST_SPEAKER_SIMILARITY


@dataclass(frozen=True)
class DecompositionConfig:
    num_threads: int = 2
    provider: str = "cpu"
    auto_download: bool = True

    num_speakers: int = -1
    max_speakers: int = 8
    voiceprint_model: str = "eres2net_base"
    diarization_embedding: str = "eres2net_base"
    cluster_threshold: float = 0.5
    speaker_count_mode: str = "adaptive"
    min_speaker_eigengap: float = 0.01
    min_cluster_weight_ratio: float = 0.03
    min_solo_evidence_seconds: float = 1.0
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5
    diarization_boundary_padding_seconds: float = 0.25
    min_speaker_track_seconds: float = 0.6
    min_track_rms_dbfs: float = -40.0
    duplicate_similarity: float = 0.92
    duplicate_waveform_similarity: float = 0.40
    reference_seconds: float = 5.0
    use_full_context_embedding: bool = True
    enforce_extraction_consistency: bool = True
    extraction_consistency_threshold: float = 0.35
    extraction_consistency_margin: float = 0.05
    enable_crosstalk_gating: bool = True

    enable_diarization: bool = True
    enable_target_extraction: bool = True
    enable_blind_speaker_separation: bool = True
    continuous_sepformer_stems: bool = False
    enable_blind_speaker_discovery: bool = True
    enable_music_separation: bool = True
    enable_event_tracks: bool = True
    music_first_speaker_similarity: float = _MUSIC_FIRST_SPEAKER_SIMILARITY

    event_window_seconds: float = 2.0
    event_hop_seconds: float = 1.0
    event_threshold: float = 0.30
    min_event_track_seconds: float = 0.5
    event_target_rms_dbfs: float = -20.0
    event_peak_ceiling_dbfs: float = -1.0
    semantic_speech_threshold: float = 0.35
    fade_ms: float = 15.0
    overwrite: bool = False
    refine_crowded_speech: bool = False
    cinematic_vocals: bool = False
    recover_dialogue_gaps: bool = False

    def __post_init__(self) -> None:
        if self.num_threads < 1:
            raise ValueError("num_threads must be positive")
        if self.max_speakers < 1:
            raise ValueError("max_speakers must be positive")
        if self.num_speakers != -1 and not 1 <= self.num_speakers <= self.max_speakers:
            raise ValueError("num_speakers must be -1 or between 1 and max_speakers")
        allowed_voiceprint_models = {
            "campplus",
            "eres2net_base",
            "wespeaker_en_r34_lm",
        }
        allowed_diarization_models = {"campplus", "eres2net_base"}
        if self.voiceprint_model not in allowed_voiceprint_models:
            raise ValueError(
                "voiceprint_model 必须是 campplus、eres2net_base 或 wespeaker_en_r34_lm"
            )
        if self.diarization_embedding not in allowed_diarization_models:
            raise ValueError("diarization_embedding 必须是 campplus 或 eres2net_base")
        if self.speaker_count_mode not in SPEAKER_COUNT_MODES:
            raise ValueError("speaker_count_mode 必须是 adaptive 或 threshold")
        if not 0.0 <= self.min_cluster_weight_ratio < 0.5:
            raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
        if not 0.0 <= self.min_solo_evidence_seconds <= 10.0:
            raise ValueError("min_solo_evidence_seconds must be between 0 and 10")
        for name in (
            "cluster_threshold",
            "min_speaker_eigengap",
            "duplicate_similarity",
            "duplicate_waveform_similarity",
            "event_threshold",
            "semantic_speech_threshold",
            "extraction_consistency_threshold",
            "extraction_consistency_margin",
            "music_first_speaker_similarity",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.min_speaker_track_seconds <= 0 or self.min_event_track_seconds <= 0:
            raise ValueError("Minimum track durations must be positive")
        if self.event_window_seconds <= 0 or self.event_hop_seconds <= 0:
            raise ValueError("Event window and hop must be positive")
        if self.reference_seconds < 3.0:
            raise ValueError("reference_seconds must be at least 3 seconds for VoxLock")
        if not 0.0 <= self.diarization_boundary_padding_seconds <= 1.0:
            raise ValueError(
                "diarization_boundary_padding_seconds must be between 0 and 1"
            )
