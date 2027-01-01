"""只调整流式 Silero 的检测电平，按检测器的采样时钟保留原始波形。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, SupportsIndex

import numpy as np
import sherpa_onnx

from .._audio_clock import integer
from ..config import EngineConfig
from ..errors import ModelError
from ..vad import detector_buffer_seconds


def stream_vad_gain(value: SupportsIndex) -> int:
    # MaskedArray 的 __index__ 会直接暴露被掩码隐藏的整数。
    if np.ma.is_masked(value):
        raise ValueError("vad_gain 不能是被掩码隐藏的值")
    gain = integer(value, "vad_gain")
    if gain not in (1, 2, 4, 8, 16):
        raise ValueError("vad_gain 须为整数 1、2、4、8 或 16")
    return gain


@dataclass(frozen=True)
class _Segment:
    start: int
    samples: np.ndarray


class LevelDetector:
    """给单个 Silero 实例加增益，原始采样只保留与其环形缓冲等长的一段。"""

    def __init__(
        self, native: sherpa_onnx.VoiceActivityDetector, config: EngineConfig, gain: int
    ) -> None:
        self.native = native
        self._gain = gain
        capacity = config.sample_rate * detector_buffer_seconds(config)
        self._pcm = np.empty(capacity, dtype=np.float32)
        self._end = 0

    def accept_waveform(self, frame: np.ndarray) -> None:
        # 所有路径（含补零和硬切预热）每次只送一帧 512 点。
        size = len(frame)
        pos = self._end % len(self._pcm)
        head = min(size, len(self._pcm) - pos)
        self._pcm[pos : pos + head] = frame[:head]
        self._pcm[: size - head] = frame[head:]
        self._end += size

        # 只在需要时对当帧逐档退让，不让增益导致削波或浮点溢出。
        peak = float(np.max(np.abs(frame)))
        gain = self._gain
        while gain > 1 and peak * gain > 1:
            gain //= 2
        self.native.accept_waveform(frame * gain)

    @property
    def front(self) -> _Segment:
        """原生结果中的波形已经变过电平。只用它的起点和长度查原始采样。"""
        segment = self.native.front
        try:
            start = integer(segment.start, "VAD start")
        except ValueError as exc:
            raise ModelError("VAD 片段起点无效") from exc
        size = len(segment.samples)
        lo = max(0, self._end - len(self._pcm))
        if start < lo or start + size > self._end:
            raise ModelError("VAD 片段超出原始音频缓冲范围")
        pos = start % len(self._pcm)
        head = min(size, len(self._pcm) - pos)
        samples = np.concatenate(
            (self._pcm[pos : pos + head], self._pcm[: size - head])
        )
        return _Segment(start, samples)

    def reset(self) -> None:
        self.native.reset()
        self._end = 0

    def __getattr__(self, name: str) -> Any:
        # 活动、队列状态和 flush 仍由原生检测器管理。flush 也用于中途收口，
        # 只有 reset 会将下一帧的本地坐标移回零点。
        return getattr(self.native, name)
