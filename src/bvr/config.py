"""经过校验的引擎配置喵。"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from math import log10

import numpy as np

from ._audio_clock import finite_real, integer, seconds
from ._options import boolean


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
_MAX_SPEECH_SECONDS = 60
_INT32_MAX = np.iinfo(np.int32).max


def _check_levels(target: float, ceiling: float) -> None:
    """避免归一化把有效人声变成全零，或给 float32 乘法传入无限增益。"""
    # normalization_parameters 只对 RMS > 1e-9 的片段求增益。最弱的
    # 非静音片段也要容得下 target / RMS，不能只看 dB 数字是否有限。
    pcm = np.finfo(np.float32)
    if not 20 * log10(float(pcm.tiny)) <= target <= 20 * log10(float(pcm.max) * 1e-9):
        raise ValueError("target_rms_dbfs 超出 float32 归一化范围")
    if not 20 * log10(float(pcm.tiny)) <= ceiling <= 20 * log10(float(pcm.max)):
        raise ValueError("peak_ceiling_dbfs 超出 float32 电平范围")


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

    def _normalize_options(self) -> None:
        """先检查类型和有限性，再应用模型预设与跨字段约束。"""
        for option in fields(EngineConfig):
            name = option.name
            value = getattr(self, name)
            kind = type(option.default)
            if kind is bool:
                value = boolean(value, name)
            elif kind is int:
                value = integer(value, name)
            elif kind is float or option.default is None:
                # 三项可空的上下文及注册阈值均为 float | None。
                if option.default is None and value is None:
                    continue
                if isinstance(value, np.timedelta64):
                    raise ValueError(f"{name} 必须是有限实数")
                convert = seconds if name.endswith("_seconds") else finite_real
                value = convert(value, name)
            elif kind in (str, DenoiseMode):
                if not isinstance(value, str):
                    raise ValueError(f"{name} 必须是字符串")
                value = str.__str__(value)
                if kind is DenoiseMode:
                    value = DenoiseMode(value)
            object.__setattr__(self, name, value)

    def _check_vad(self) -> None:
        # Silero 在 float32 下判断阈值。紧贴 1 的双精度数也可能被舍入到 1。
        if (
            not 0.01 < self.vad_threshold < 1
            or not 0.01 < float(np.float32(self.vad_threshold)) < 1
        ):
            raise ValueError("vad_threshold 按 float32 换算后须大于 0.01 且小于 1")
        for name in ("min_silence_ms", "min_speech_ms"):
            ms = getattr(self, name)
            # 原生检测器先转 float32 秒数，再换成 int32 采样点。
            if (
                not 0 < ms <= _INT32_MAX // (self.sample_rate // 1000)
                or float(np.float32(ms / 1000) * np.float32(self.sample_rate))
                > _INT32_MAX
            ):
                raise ValueError(f"{name} 必须是正整数，采样数须在 int32 范围内")

    def __post_init__(self) -> None:
        """冻结后再做一次集中校验，并把占位值替换成真实配置喵。"""
        self._normalize_options()
        # 模型只吃 16 kHz，其他采样率直接拒绝，别想着偷偷跑。
        if self.sample_rate != 16000:
            raise ValueError("BVR models require sample_rate=16000")
        self._check_vad()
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
            and not 0.0 <= self.full_context_max_rejected_ratio <= 1.0
        ):
            raise ValueError("full_context_max_rejected_ratio must be between 0 and 1")
        if (
            self.full_context_max_rejected_region_seconds is not None
            and not 0.0
            <= self.full_context_max_rejected_region_seconds
            <= self.max_speech_seconds
        ):
            raise ValueError(
                "full_context_max_rejected_region_seconds must be between 0 and max_speech_seconds"
            )
        # 所有「概率/比例」类参数统一限制在 [0, 1]，漏掉一个都会出怪事喵。
        unit_values = {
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
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        # 以下是一组跨字段约束：时长、阈值、窗口的上下界都要互相自洽。
        if not 0.5 <= self.max_speech_seconds <= _MAX_SPEECH_SECONDS:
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
        if round(self.embedding_window_seconds * self.sample_rate) > _INT32_MAX:
            raise ValueError("embedding_window_seconds 超出 int32 采样点范围")
        if not 0 < self.embedding_hop_seconds <= self.embedding_window_seconds:
            raise ValueError(
                "embedding_hop_seconds must be positive and no larger than the window"
            )
        if round(self.embedding_hop_seconds * self.sample_rate) < 1:
            raise ValueError("embedding_hop_seconds 换算后至少需要一个采样点")
        _check_levels(self.target_rms_dbfs, self.peak_ceiling_dbfs)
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
        if not 1 <= self.num_threads <= _INT32_MAX:
            raise ValueError("num_threads 必须是 int32 范围内的正整数")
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
