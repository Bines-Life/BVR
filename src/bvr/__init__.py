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
from .gallery import Gallery
from .models import default_data_dir, default_models_dir, ensure_models, model_status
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
    "TimelineClip",
    "TimelineProject",
    "Track",
    "TrackKind",
    "VerificationResult",
    "VerificationStatus",
    "VoiceprintEngine",
    "compute_calibration",
    "default_data_dir",
    "default_models_dir",
    "ensure_models",
    "model_status",
]

__version__ = "0.2.0"
