"""Per-recording endpoint detection for successive 16 kHz mono PCM chunks."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sherpa_onnx

from ..timeline import Utterance


class TranscriptionStream:
    """Single-producer stream. Each accepted caption is final and emitted once."""

    def __init__(
        self,
        detector: sherpa_onnx.VoiceActivityDetector,
        decode: Callable[[np.ndarray, int], Utterance | None],
    ) -> None:
        self._vad = detector
        self._decode = decode
        self._tail = np.empty(0, dtype=np.float32)
        self._received = 0
        self._closed = False

    def accept(self, samples: np.ndarray) -> tuple[Utterance, ...]:
        """Feed any number of consecutive normalized floats or signed int16 samples."""
        if self._closed:
            raise ValueError("转写流已结束")
        chunk = np.asarray(samples)
        if chunk.ndim != 1:
            raise ValueError("流式输入需要 16 kHz 单声道 PCM")
        if chunk.dtype == np.int16:
            chunk = chunk.astype(np.float32) / 32768.0
        elif np.issubdtype(chunk.dtype, np.floating):
            chunk = np.asarray(chunk, dtype=np.float32)
        else:
            raise ValueError("流式 PCM 需要浮点或 int16 采样")
        if not np.isfinite(chunk).all():
            raise ValueError("流式 PCM 含有无效采样")
        self._received += len(chunk)
        if len(self._tail):
            chunk = np.concatenate((self._tail, chunk))
        stop = len(chunk) // 512 * 512
        self._tail = chunk[stop:].copy()
        captions = []
        for pos in range(0, stop, 512):
            self._vad.accept_waveform(chunk[pos : pos + 512])
            if not self._vad.empty():
                captions.extend(self._drain())
        return tuple(captions)

    def flush(self) -> tuple[Utterance, ...]:
        """Finish the recording, including speech without trailing silence."""
        if self._closed:
            return ()
        self._closed = True
        if len(self._tail):
            self._vad.accept_waveform(np.pad(self._tail, (0, 512 - len(self._tail))))
        self._vad.flush()
        return tuple(self._drain())

    def _drain(self) -> list[Utterance]:
        captions = []
        while not self._vad.empty():
            segment = self._vad.front
            start = int(segment.start)
            samples = np.asarray(segment.samples, dtype=np.float32)[
                : self._received - start
            ]
            self._vad.pop()
            caption = self._decode(samples, start)
            if caption is not None:
                captions.append(caption)
        return captions
