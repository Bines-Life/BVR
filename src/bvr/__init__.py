"""BVR: local voiceprint recognition with speech/noise gating."""

from .calibration import compute_calibration
from .config import DenoiseMode, EngineConfig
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
    "VerificationResult",
    "VerificationStatus",
    "VoiceprintEngine",
    "compute_calibration",
    "default_data_dir",
    "default_models_dir",
    "ensure_models",
    "model_status",
]

__version__ = "0.1.0"
