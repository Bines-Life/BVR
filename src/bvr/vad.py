"""基于 Silero ONNX 的语音活动检测，输出确定性的分段结果喵。"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .config import EngineConfig
from .errors import ModelError


@dataclass(frozen=True)
class SpeechSegment:
    """一段语音在采样点上的起止位置喵。"""

    start_sample: int
    end_sample: int

    def seconds(self, sample_rate: int) -> tuple[float, float]:
        """换算成 ``(起始秒, 结束秒)``喵。"""
        return self.start_sample / sample_rate, self.end_sample / sample_rate


def detector_buffer_seconds(config: EngineConfig) -> int:
    """原生检测器与流式增益的原始音频缓冲采用同一容量。"""
    return max(30, int(config.max_speech_seconds * 4))


class SileroSegmenter:
    """封装 Silero VAD 检测器，把音频切成语音段喵。"""

    def __init__(self, model_path: Path | str, config: EngineConfig):
        """加载 VAD 模型并按配置校验，持有一把可重入锁保护检测器状态喵。"""
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelError(f"Silero VAD 模型不存在：{self.model_path}")
        self.config = config
        self._vad_config = self._build_vad_config(config)
        self._vad = self.new_detector()
        self._lock = threading.RLock()

    def _build_vad_config(self, config: EngineConfig) -> sherpa_onnx.VadModelConfig:
        """按给定引擎配置构造一份 Silero VAD 配置喵。"""
        silero = sherpa_onnx.SileroVadModelConfig(
            model=str(self.model_path),
            threshold=config.vad_threshold,
            min_silence_duration=config.min_silence_ms / 1000.0,
            min_speech_duration=config.min_speech_ms / 1000.0,
            max_speech_duration=config.max_speech_seconds,
            # Silero 固定按 512 采样点一帧喂入（16 kHz 下约 32 ms），别改喵。
            window_size=512,
        )
        vad_config = sherpa_onnx.VadModelConfig(
            silero_vad=silero,
            sample_rate=config.sample_rate,
            num_threads=config.num_threads,
            provider=config.provider,
            debug=False,
        )
        if not vad_config.validate():
            raise ModelError("Silero VAD 配置无效")
        return vad_config

    def new_detector(
        self, config: EngineConfig | None = None
    ) -> sherpa_onnx.VoiceActivityDetector:
        """用同一套模型设置新建独立的流式 VAD 状态机喵。

        ``buffer_size_in_seconds`` 至少给 30 秒，同时要容得下约 4 倍最大语音段，
        不然长段语音还没输出就被挤掉了。``config`` 为空时沿用构造时的配置；
        流式转写可以传入单独的参数配置，不用为不同的端点窗口重新加载模型喵。
        """
        active = self.config if config is None else config
        vad_config = (
            self._vad_config if config is None else self._build_vad_config(config)
        )
        return sherpa_onnx.VoiceActivityDetector(
            vad_config,
            buffer_size_in_seconds=detector_buffer_seconds(active),
        )

    def segments(
        self,
        samples: np.ndarray,
        sample_rate: int | None = None,
        *,
        input_mean: float = 0.0,
        input_gain: float = 1.0,
    ) -> list[SpeechSegment]:
        """对一维单声道音频跑 VAD，返回按出现顺序排列的语音段喵。

        采样率不符或输入不是一维时抛 ``ValueError``；空音频返回空列表。
        可选的输入均值和增益只用于本次检测，按帧计算 (PCM - input_mean) * input_gain。
        每次调用前会 ``reset`` 检测器，所以多次调用之间互不影响。
        """
        rate = sample_rate or self.config.sample_rate
        if rate != self.config.sample_rate:
            raise ValueError(f"VAD 需要 {self.config.sample_rate} Hz，收到 {rate} Hz")
        limit = float(np.finfo(np.float32).max)
        if not -limit <= input_mean <= limit or not 0 < input_gain <= limit:
            raise ValueError("VAD 输入均值和增益必须在 float32 范围内，增益必须为正")
        adjust = input_mean != 0.0 or input_gain != 1.0
        # 需要调节的输入会逐帧产生连续数组，可直接接受只读、跨步采样。
        audio = (
            np.asarray(samples, dtype=np.float32)
            if adjust
            else np.ascontiguousarray(samples, dtype=np.float32)
        )
        if audio.ndim != 1:
            raise ValueError("VAD 输入必须是一维单声道数组")
        if len(audio) == 0:
            return []
        # 与模型配置里的 512 点窗长保持一致，尾部不足一帧要补零。
        window = 512
        with self._lock:
            self._vad.reset()
            for offset in range(0, len(audio), window):
                chunk = audio[offset : offset + window]
                if adjust:
                    # 在补零前缩放真实采样。只分配一帧，不写入调用方的 PCM。
                    try:
                        with np.errstate(over="raise", invalid="raise"):
                            chunk = np.subtract(chunk, input_mean, dtype=np.float32)
                            chunk *= input_gain
                    except FloatingPointError as exc:
                        raise ValueError("VAD 输入均值或增益超出有效范围") from exc
                if len(chunk) < window:
                    chunk = np.pad(chunk, (0, window - len(chunk)))
                self._vad.accept_waveform(chunk.tolist())
            # flush 把缓冲里剩余的语音判定结果冲出来，别漏掉末尾。
            self._vad.flush()
            result: list[SpeechSegment] = []
            while not self._vad.empty():
                segment = self._vad.front
                start = int(segment.start)
                # segment.end 可能包含补零部分，用样本数重算并夹回真实音频长度。
                end = start + len(segment.samples)
                end = min(end, len(audio))
                if end > start:
                    result.append(SpeechSegment(start, end))
                self._vad.pop()
            return result
