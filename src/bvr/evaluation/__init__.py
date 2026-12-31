"""可复现的音源分离、说话人 trial 和 diarization 评测接口喵。

这里只做聚合导出，真正的实现在各个子模块里，杂鱼主人按需 import 就行。
"""

from .audio import (
    apply_room_response,
    discover_room_responses,
    load_room_response,
    mix_at_snr,
)
from .diarization import diarization_metrics, parse_rttm, timeline_to_turns
from .models import (
    DiarizationMetrics,
    DiarizationTurn,
    SeparationCase,
    SeparationCaseResult,
    SeparationReport,
    SpeakerEvaluationReport,
    SpeakerTrial,
    SpeakerTrialScore,
)
from .separation import (
    evaluate_separation,
    librimix_manifest,
    load_separation_manifest,
    permutation_metrics,
    projection_cross_talk_db,
    si_sdr,
)
from .speaker import evaluate_speaker_trials, load_trial_list, min_dcf
from .transcript import (
    TranscriptMatch,
    TranscriptMetrics,
    transcript_metrics,
    transcript_tracks,
)

__all__ = [
    "DiarizationMetrics",
    "DiarizationTurn",
    "SeparationCase",
    "SeparationCaseResult",
    "SeparationReport",
    "SpeakerEvaluationReport",
    "SpeakerTrial",
    "SpeakerTrialScore",
    "TranscriptMatch",
    "TranscriptMetrics",
    "apply_room_response",
    "diarization_metrics",
    "discover_room_responses",
    "evaluate_separation",
    "evaluate_speaker_trials",
    "librimix_manifest",
    "load_room_response",
    "load_separation_manifest",
    "load_trial_list",
    "min_dcf",
    "mix_at_snr",
    "parse_rttm",
    "permutation_metrics",
    "projection_cross_talk_db",
    "si_sdr",
    "timeline_to_turns",
    "transcript_metrics",
    "transcript_tracks",
]
