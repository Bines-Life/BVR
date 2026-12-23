"""Silero ONNX speech activity detection with deterministic segmentation."""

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
    start_sample: int
    end_sample: int

    def seconds(self, sample_rate: int) -> tuple[float, float]:
        return self.start_sample / sample_rate, self.end_sample / sample_rate


class SileroSegmenter:
    def __init__(self, model_path: Path | str, config: EngineConfig):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise ModelError(f"Silero VAD 模型不存在：{self.model_path}")
        self.config = config
        silero = sherpa_onnx.SileroVadModelConfig(
            model=str(self.model_path),
            threshold=config.vad_threshold,
            min_silence_duration=config.min_silence_ms / 1000.0,
            min_speech_duration=config.min_speech_ms / 1000.0,
            max_speech_duration=config.max_speech_seconds,
            window_size=512,
        )
        self._vad_config = sherpa_onnx.VadModelConfig(
            silero_vad=silero,
            sample_rate=config.sample_rate,
            num_threads=config.num_threads,
            provider=config.provider,
            debug=False,
        )
        if not self._vad_config.validate():
            raise ModelError("Silero VAD 配置无效")
        self._vad = self.new_detector()
        self._lock = threading.RLock()

    def new_detector(self) -> sherpa_onnx.VoiceActivityDetector:
        """Create independent streaming VAD state with the same model settings."""
        return sherpa_onnx.VoiceActivityDetector(
            self._vad_config,
            buffer_size_in_seconds=max(30, int(self.config.max_speech_seconds * 4)),
        )

    def segments(
        self, samples: np.ndarray, sample_rate: int | None = None
    ) -> list[SpeechSegment]:
        rate = sample_rate or self.config.sample_rate
        if rate != self.config.sample_rate:
            raise ValueError(f"VAD 需要 {self.config.sample_rate} Hz，收到 {rate} Hz")
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("VAD 输入必须是一维单声道数组")
        if len(audio) == 0:
            return []
        window = 512
        with self._lock:
            self._vad.reset()
            for offset in range(0, len(audio), window):
                chunk = audio[offset : offset + window]
                if len(chunk) < window:
                    chunk = np.pad(chunk, (0, window - len(chunk)))
                self._vad.accept_waveform(chunk.tolist())
            self._vad.flush()
            result: list[SpeechSegment] = []
            while not self._vad.empty():
                segment = self._vad.front
                start = int(segment.start)
                end = start + len(segment.samples)
                end = min(end, len(audio))
                if end > start:
                    result.append(SpeechSegment(start, end))
                self._vad.pop()
            return result
