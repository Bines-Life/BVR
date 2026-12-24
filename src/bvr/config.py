"""经过校验的引擎配置喵。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DenoiseMode(str, Enum):
    """控制提取 embedding 前何时运行语音增强器喵。"""

    # 关闭增强；auto 仅在语义判定有干扰时才增强；always 每段都增强。
    OFF = "off"
    AUTO = "auto"
    ALWAYS = "always"


# 各 embedding 模型的默认匹配阈值起点，换麦克风/人群后要自己再校准喵。
# 融合模型取 3:1 加权后的折中值。
SPEAKER_MODEL_MATCH_THRESHOLDS = {
    "campplus": 0.50,
    "eres2net_base": 0.525,
    "wespeaker_en_r34_lm": 0.42,
    "titanet_large": 0.40,
    "eres2net_wespeaker": (3 * 0.525 + 0.42) / 4,
}

# 合法模型名的顺序来源，dict 保序所以直接拿它做 tuple。
SPEAKER_MODELS = tuple(SPEAKER_MODEL_MATCH_THRESHOLDS)
# 哨兵值：-1 表示「还没指定阈值，按模型查表」，别当成正常阈值用。
_AUTO_MATCH_THRESHOLD = -1.0


@dataclass(frozen=True)
class EngineConfig:
    """语音门控、embedding 与匹配的运行时设置喵。

    ``match_threshold`` 默认按模型给一个起点，也可以显式覆盖。部署时应该用
    自己的麦克风和注册人群重新校准它，别直接信默认值啦。
    """

    sample_rate: int = 16000

    # VAD（语音活动检测）参数。
    vad_threshold: float = 0.5
    min_silence_ms: int = 350
    min_speech_ms: int = 250
    max_speech_seconds: float = 10.0

    # 整体输入资格门槛。
    min_audio_seconds: float = 0.25
    max_audio_seconds: float = 1800.0
    min_speech_seconds: float = 0.8
    min_enrollment_seconds: float = 3.0

    # 基于 AudioSet 打分的语义语音/噪声门控。
    enable_semantic_filter: bool = True
    speech_probability_threshold: float = 0.35
    min_raw_speech_evidence: float = 0.15
    high_interference_threshold: float = 0.75
    residual_interference_threshold: float = 0.40

    # 语音增强与 embedding 窗长参数。
    enable_denoiser: bool = True
    denoise_mode: DenoiseMode = DenoiseMode.AUTO
    embedding_window_seconds: float = 2.0
    embedding_hop_seconds: float = 1.0
    target_rms_dbfs: float = -20.0
    peak_ceiling_dbfs: float = -1.0
    use_full_context_embedding: bool = True
    full_context_max_seconds: float = 60.0
    min_full_context_speech_ratio: float = 0.40
    # None 表示采用 embedding 模型预设。要覆盖就两个值一起显式设置：
    # 单个被 VAD 拒绝的区域，只有短于区域上限且被拒总长占比不超限时才容忍喵。
    full_context_max_rejected_ratio: float | None = None
    full_context_max_rejected_region_seconds: float | None = None

    # 识别与注册参数。
    embedding_model: str = "eres2net_base"
    match_threshold: float = _AUTO_MATCH_THRESHOLD
    match_margin: float = 0.05
    min_enrollment_consistency: float = 0.20
    warn_enrollment_consistency: float = 0.40
    reject_inconsistent_input: bool = True
    min_input_consistency: float = 0.05
    top_k: int = 5

    # 音频健全性（削波、过小音量）检查上限。
    min_peak_dbfs: float = -55.0
    max_clipping_ratio: float = 0.02

    # ONNX Runtime 设置。
    num_threads: int = 2
    provider: str = "cpu"
    auto_download: bool = True

    # 兼容旧行为：允许用旧版整段原声配方读取旧声纹库；后者控制注册样本相似度下限。
    legacy_raw_context: bool = False
    min_enrollment_sample_similarity: float | None = None

    def __post_init__(self) -> None:
        """冻结后再做一次集中校验，并把占位值替换成真实配置喵。"""
        # 模型只吃 16 kHz，其他采样率直接拒绝，别想着偷偷跑。
        if self.sample_rate != 16000:
            raise ValueError("BVR models require sample_rate=16000")
        if isinstance(self.denoise_mode, str):
            object.__setattr__(self, "denoise_mode", DenoiseMode(self.denoise_mode))
        if self.embedding_model not in SPEAKER_MODEL_MATCH_THRESHOLDS:
            allowed = "、".join(SPEAKER_MODEL_MATCH_THRESHOLDS)
            raise ValueError(f"embedding_model 必须是 {allowed}")
        # 哨兵值在这里替换成当前模型对应的默认阈值。
        if self.match_threshold == _AUTO_MATCH_THRESHOLD:
            object.__setattr__(
                self,
                "match_threshold",
                SPEAKER_MODEL_MATCH_THRESHOLDS[self.embedding_model],
            )
        if self.min_enrollment_sample_similarity is not None and not (
            0.0 <= self.min_enrollment_sample_similarity <= 1.0
        ):
            raise ValueError("min_enrollment_sample_similarity must be between 0 and 1")
        if (
            self.full_context_max_rejected_ratio is not None
            and not 0.0 <= float(self.full_context_max_rejected_ratio) <= 1.0
        ):
            raise ValueError("full_context_max_rejected_ratio must be between 0 and 1")
        if (
            self.full_context_max_rejected_region_seconds is not None
            and not 0.0
            <= float(self.full_context_max_rejected_region_seconds)
            <= self.max_speech_seconds
        ):
            raise ValueError(
                "full_context_max_rejected_region_seconds must be between 0 and max_speech_seconds"
            )
        # 所有「概率/比例」类参数统一限制在 [0, 1]，漏掉一个都会出怪事喵。
        unit_values = {
            "vad_threshold": self.vad_threshold,
            "speech_probability_threshold": self.speech_probability_threshold,
            "min_raw_speech_evidence": self.min_raw_speech_evidence,
            "high_interference_threshold": self.high_interference_threshold,
            "residual_interference_threshold": self.residual_interference_threshold,
            "match_threshold": self.match_threshold,
            "match_margin": self.match_margin,
            "min_enrollment_consistency": self.min_enrollment_consistency,
            "warn_enrollment_consistency": self.warn_enrollment_consistency,
            "min_input_consistency": self.min_input_consistency,
            "min_full_context_speech_ratio": self.min_full_context_speech_ratio,
            "max_clipping_ratio": self.max_clipping_ratio,
        }
        for name, value in unit_values.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        # 以下是一组跨字段约束：时长、阈值、窗口的上下界都要互相自洽。
        if self.min_speech_ms <= 0 or self.min_silence_ms < 0:
            raise ValueError("VAD durations must be positive")
        if not 0.5 <= self.max_speech_seconds <= 60.0:
            raise ValueError("max_speech_seconds must be between 0.5 and 60")
        if self.min_audio_seconds <= 0 or self.min_speech_seconds <= 0:
            raise ValueError("Minimum audio durations must be positive")
        if self.max_audio_seconds <= self.min_audio_seconds:
            raise ValueError("max_audio_seconds must exceed min_audio_seconds")
        if self.min_speech_seconds > self.max_speech_seconds:
            raise ValueError("min_speech_seconds cannot exceed max_speech_seconds")
        if self.min_enrollment_seconds < self.min_speech_seconds:
            raise ValueError(
                "min_enrollment_seconds cannot be below min_speech_seconds"
            )
        if self.embedding_window_seconds < 1.0:
            raise ValueError("embedding_window_seconds must be at least 1 second")
        if not 0 < self.embedding_hop_seconds <= self.embedding_window_seconds:
            raise ValueError(
                "embedding_hop_seconds must be positive and no larger than the window"
            )
        if self.min_peak_dbfs >= self.target_rms_dbfs:
            raise ValueError("min_peak_dbfs must be below target_rms_dbfs")
        if self.target_rms_dbfs >= self.peak_ceiling_dbfs:
            raise ValueError("target_rms_dbfs must be below peak_ceiling_dbfs")
        if not self.embedding_window_seconds <= self.full_context_max_seconds:
            raise ValueError(
                "full_context_max_seconds must be at least embedding_window_seconds"
            )
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if self.num_threads < 1:
            raise ValueError("num_threads must be positive")
        if not self.provider.strip():
            raise ValueError("provider must not be empty")

    @property
    def embedding_recipe_suffix(self) -> str:
        """把会改变 embedding 向量空间的设置拼成一段指纹后缀喵。

        这些参数一变，同一段音频的 embedding 就不可比了，所以声纹库和缓存键
        都要带上它。
        """
        suffix = (
            f":w{self.embedding_window_seconds:.3f}"
            f":h{self.embedding_hop_seconds:.3f}"
            f":rms{self.target_rms_dbfs:.1f}"
            f":peak{self.peak_ceiling_dbfs:.1f}"
        )
        if self.use_full_context_embedding:
            suffix += (
                f":ctx{self.full_context_max_seconds:.1f}"
                f":cr{self.min_full_context_speech_ratio:.2f}"
            )
            rejected_ratio, rejected_seconds = self.full_context_rejection_limits
            # 只有开启整段上下文才需要追加上下文窗口、语音占比等标记。
            if rejected_ratio > 0.0 or rejected_seconds > 0.0:
                suffix += f":rr{rejected_ratio:.2f}:rs{rejected_seconds:.2f}:agg3"
            else:
                suffix += ":agg2"
            if not self.legacy_raw_context:
                suffix += ":gated-enhancement"
        return suffix

    @property
    def full_context_rejection_limits(self) -> tuple[float, float]:
        """返回实际生效的 ``(比例, 单区域秒数)`` 拒绝容忍上限喵。"""
        if (
            self.full_context_max_rejected_ratio is None
            and self.full_context_max_rejected_region_seconds is None
        ):
            # 预设：只有 wespeaker 模型允许少量被拒区域，其他模型一律零容忍。
            if self.embedding_model == "wespeaker_en_r34_lm":
                return 0.15, 0.60
            return 0.0, 0.0
        return (
            float(self.full_context_max_rejected_ratio or 0.0),
            float(self.full_context_max_rejected_region_seconds or 0.0),
        )
