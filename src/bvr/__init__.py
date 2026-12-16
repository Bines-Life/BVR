"""BVR: local multitrack audio decomposition and voiceprint recognition."""

from .calibration import compute_calibration
from .config import DenoiseMode, EngineConfig
from .decomposer import Decomposer, DecompositionConfig
from .engine import VoiceprintEngine
from .errors import (
    AudioLoadError,
    BvrError,
    CalibrationError,
    EnrollmentError,
    GalleryError,
    ModelChecksumError,
    ModelError,
    ModelMismatchError,
    ModelUnavailableError,
    ProfileExistsError,
    ProfileNotFoundError,
)
from .evaluation import (
    apply_room_response,
    diarization_metrics,
    discover_room_responses,
    evaluate_separation,
    evaluate_speaker_trials,
    load_room_response,
    mix_at_snr,
    permutation_metrics,
    projection_cross_talk_db,
    si_sdr,
)
from .gallery import Gallery
from .models import default_data_dir, default_models_dir, ensure_models, model_status
from .speaker_clustering import (
    SpeakerClusteringResult,
    cluster_speaker_embeddings,
    match_to_prototypes,
)
from .timeline import RenderMode, TimelineClip, TimelineProject, Track, TrackKind
from .types import (
    AnalysisReport,
    AnalysisStatus,
    CalibrationReport,
    Candidate,
    EnrollmentResult,
    IdentificationResult,
    ProfileSummary,
    RecognitionStatus,
    RegionMatch,
    VerificationResult,
    VerificationStatus,
)

__all__ = [
    "AnalysisReport",
    "AnalysisStatus",
    "AudioLoadError",
    "BvrError",
    "CalibrationError",
    "CalibrationReport",
    "Candidate",
    "Decomposer",
    "DecompositionConfig",
    "DenoiseMode",
    "EngineConfig",
    "EnrollmentError",
    "EnrollmentResult",
    "Gallery",
    "GalleryError",
    "IdentificationResult",
    "ModelChecksumError",
    "ModelError",
    "ModelMismatchError",
    "ModelUnavailableError",
    "ProfileExistsError",
    "ProfileNotFoundError",
    "ProfileSummary",
    "RecognitionStatus",
    "RegionMatch",
    "RenderMode",
    "SpeakerClusteringResult",
    "TimelineClip",
    "TimelineProject",
    "Track",
    "TrackKind",
    "VerificationResult",
    "VerificationStatus",
    "VoiceprintEngine",
    "apply_room_response",
    "cluster_speaker_embeddings",
    "compute_calibration",
    "default_data_dir",
    "default_models_dir",
    "diarization_metrics",
    "discover_room_responses",
    "ensure_models",
    "evaluate_separation",
    "evaluate_speaker_trials",
    "load_room_response",
    "match_to_prototypes",
    "mix_at_snr",
    "model_status",
    "permutation_metrics",
    "projection_cross_talk_db",
    "si_sdr",
]

__version__ = "0.7.0"
