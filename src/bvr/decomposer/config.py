"""对外公开的分解配置项喵。"""

from __future__ import annotations

from dataclasses import dataclass

from .._audio_clock import sample_grid, seconds
from ..config import SPEAKER_MODELS
from ..speaker_clustering import SPEAKER_COUNT_MODES
from .constants import _MUSIC_FIRST_SPEAKER_SIMILARITY

# `single` 输出模式：speech 只留说话人轨和背景残差，vocal 只留歌声轨，all 输出完整工程。
SINGLE_MODES = ("speech", "vocal", "all", "remix")


@dataclass(frozen=True)
class DecompositionConfig:
    """多轨分解的全部可调参数，实例化后不可变，构造时会校验取值范围喵。"""

    # 推理线程数与 Provider；auto_download 控制是否自动拉模型
    num_threads: int = 2
    provider: str = "cpu"
    auto_download: bool = True

    # 说话人数量与聚类相关参数；num_speakers=-1 表示自动判断
    num_speakers: int = -1
    max_speakers: int = 8
    diarization_batch_size: int = 1
    voiceprint_model: str = "eres2net_base"
    diarization_embedding: str = "eres2net_base"
    cluster_threshold: float = 0.5
    speaker_count_mode: str = "adaptive"
    min_speaker_eigengap: float = 0.01
    min_cluster_weight_ratio: float = 0.03
    min_solo_evidence_seconds: float = 1.0
    # VAD 的最短开/关时长与 diarization 边界外扩，单位都是秒
    min_duration_on: float = 0.3
    min_duration_off: float = 0.5
    diarization_boundary_padding_seconds: float = 0.25
    # 单条说话人轨的最短时长与最低电平，过短或太轻的轨会被丢弃
    min_speaker_track_seconds: float = 0.6
    min_track_rms_dbfs: float = -40.0
    # 去重阈值：embedding 相似度与波形余弦相似度
    duplicate_similarity: float = 0.92
    duplicate_waveform_similarity: float = 0.40
    reference_seconds: float = 5.0
    use_full_context_embedding: bool = True
    enforce_extraction_consistency: bool = True
    extraction_consistency_threshold: float = 0.35
    extraction_consistency_margin: float = 0.05
    enable_crosstalk_gating: bool = True

    # 各条处理路线的开关
    enable_diarization: bool = True
    enable_target_extraction: bool = True
    enable_blind_speaker_separation: bool = True
    continuous_sepformer_stems: bool = False
    enable_blind_speaker_discovery: bool = True
    enable_music_separation: bool = True
    enable_event_tracks: bool = True
    music_first_speaker_similarity: float = _MUSIC_FIRST_SPEAKER_SIMILARITY
    single: str = "all"

    # 事件检测窗口、阈值与音频渲染参数
    event_window_seconds: float = 2.0
    event_hop_seconds: float = 1.0
    event_threshold: float = 0.30
    min_event_track_seconds: float = 0.5
    event_target_rms_dbfs: float = -20.0
    event_peak_ceiling_dbfs: float = -1.0
    semantic_speech_threshold: float = 0.35
    fade_ms: float = 15.0
    overwrite: bool = False
    # 实验性路线开关：拥挤语音精修、影视人声、对话缺口恢复等
    refine_crowded_speech: bool = False
    cinematic_vocals: bool = False
    recover_dialogue_gaps: bool = False
    legacy_raw_context: bool = False
    gallery_guided: bool = False
    identity_review: str = (
        "auto"  # cached dual-model review; 'on' explicitly requests required models
    )

    separator_device: str = (
        "cpu"  # torch SepFormer only; other models keep their own provider
    )

    enable_background_reduction: bool = True

    def __post_init__(self) -> None:
        """校验各配置项的合法区间，越界就抛出 `ValueError` 喵。"""
        if self.separator_device not in ("cpu", "mps"):
            raise ValueError("separator_device 必须是 cpu 或 mps")
        if self.separator_device != "cpu" and not self.enable_blind_speaker_separation:
            raise ValueError("separator_device=mps 需要开启 SepFormer")
        if self.identity_review not in ("auto", "on", "off"):
            raise ValueError("identity_review 必须是 auto、on 或 off")
        if self.single not in SINGLE_MODES:
            raise ValueError(f"single 必须是 {'、'.join(SINGLE_MODES)}")
        if self.single == "vocal" and not self.enable_music_separation:
            raise ValueError("single=vocal 需要音乐分离，不能与 --no-music 一起使用")
        if self.single == "remix" and not (
            self.enable_music_separation and self.enable_event_tracks
        ):
            raise ValueError("remix 依赖音乐分离和事件检测，不能同时关闭音乐或事件")
        # 只要说话人轨时不需要音乐分离和事件分类。
        if self.single == "speech":
            object.__setattr__(self, "enable_music_separation", False)
            object.__setattr__(self, "enable_event_tracks", False)
        if self.num_threads < 1:
            raise ValueError("num_threads must be positive")
        if self.max_speakers < 1:
            raise ValueError("max_speakers must be positive")
        if self.diarization_batch_size < 1:
            raise ValueError("diarization_batch_size must be positive")
        # num_speakers 只能是 -1 或 1..max_speakers
        if self.num_speakers != -1 and not 1 <= self.num_speakers <= self.max_speakers:
            raise ValueError("num_speakers must be -1 or between 1 and max_speakers")
        allowed_diarization_models = {"campplus", "eres2net_base"}
        if self.voiceprint_model not in SPEAKER_MODELS:
            raise ValueError(f"voiceprint_model 必须是 {', '.join(SPEAKER_MODELS)}")
        if self.diarization_embedding not in allowed_diarization_models:
            raise ValueError("diarization_embedding 必须是 campplus 或 eres2net_base")
        if self.speaker_count_mode not in SPEAKER_COUNT_MODES:
            raise ValueError("speaker_count_mode 必须是 adaptive 或 threshold")
        if not 0.0 <= self.min_cluster_weight_ratio < 0.5:
            raise ValueError("min_cluster_weight_ratio must be between 0 and 0.5")
        if not 0.0 <= self.min_solo_evidence_seconds <= 10.0:
            raise ValueError("min_solo_evidence_seconds must be between 0 and 10")
        # 下面这些参数统一要求落在 [0, 1] 区间内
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
        window = seconds(self.event_window_seconds, "event_window_seconds")
        hop = seconds(self.event_hop_seconds, "event_hop_seconds")
        if window <= 0 or hop <= 0:
            raise ValueError("Event window and hop must be positive")
        if self.enable_event_tracks or self.enable_music_separation:
            width, step = sample_grid(window, hop, 16000, tagger=True, prefix="event_")
            window, hop = width / 16000, step / 16000
        object.__setattr__(self, "event_window_seconds", window)
        object.__setattr__(self, "event_hop_seconds", hop)
        # VoxLock 参考片段至少要 3 秒
        if self.reference_seconds < 3.0:
            raise ValueError("reference_seconds must be at least 3 seconds for VoxLock")
        if not 0.0 <= self.diarization_boundary_padding_seconds <= 1.0:
            raise ValueError(
                "diarization_boundary_padding_seconds must be between 0 and 1"
            )
