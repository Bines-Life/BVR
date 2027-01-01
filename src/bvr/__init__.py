"""BVR 的对外入口：本地多轨音频分解与声纹识别喵。

这里把各子模块里常用的类型、异常和函数统一重导出，方便外部只写
``from bvr import ...`` 就行，不用关心内部怎么分层，哼。"""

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
    PairSeparationError,
    PipelineCancelledError,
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
from .pipeline import BVRPipeline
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

# 公开导出清单：没列在这里的名字不算稳定 API，别乱依赖喵。
__all__ = [
    "AnalysisReport",
    "AnalysisStatus",
    "AudioLoadError",
    "BVRPipeline",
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
    "PairSeparationError",
    "PipelineCancelledError",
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

# 包版本号，打包和诊断信息都会读它，别随手改坏啦。
__version__ = "0.8.0"
