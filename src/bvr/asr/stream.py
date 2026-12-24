"""对连续到达的 16 kHz 单声道 PCM 分块做端点检测，每条录音一路流喵。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sherpa_onnx

from ..timeline import Utterance


class TranscriptionStream:
    """单生产者流式转写；每条被接受的字幕都是定稿，只会输出一次喵。"""

    def __init__(
        self,
        detector: sherpa_onnx.VoiceActivityDetector,
        decode: Callable[[np.ndarray, int], Utterance | None],
    ) -> None:
        """保存 VAD 检测器与解码回调，并初始化跨块残留缓冲和接收计数。"""
        self._vad = detector
        self._decode = decode
        # 不足 512 采样点的尾巴留到下一块再拼，VAD 只吃 512 的整数倍。
        self._tail = np.empty(0, dtype=np.float32)
        # 已接收的总采样点数，用来按绝对位置裁剪 VAD 返回的片段。
        self._received = 0
        self._closed = False

    def accept(self, samples: np.ndarray) -> tuple[Utterance, ...]:
        """喂入任意长度的连续归一化浮点或 int16 采样，返回本次新定稿的 `Utterance`。"""
        if self._closed:
            raise ValueError("转写流已结束")
        chunk = np.asarray(samples)
        if chunk.ndim != 1:
            raise ValueError("流式输入需要 16 kHz 单声道 PCM")
        if chunk.dtype == np.int16:
            # int16 除以 32768 归一到 [-1, 1)，和浮点输入的约定一致。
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
            # 每喂一帧就立刻排空，不然内部队列会越积越多喵。
            if not self._vad.empty():
                captions.extend(self._drain())
        return tuple(captions)

    def flush(self) -> tuple[Utterance, ...]:
        """结束录音并冲刷 VAD，把没有尾部静音收尾的语音也吐出来；重复调用返回空元组。"""
        if self._closed:
            return ()
        self._closed = True
        if len(self._tail):
            # 残留尾巴右侧补零凑满一帧再送进 VAD。
            self._vad.accept_waveform(np.pad(self._tail, (0, 512 - len(self._tail))))
        self._vad.flush()
        return tuple(self._drain())

    def _drain(self) -> list[Utterance]:
        """取出 VAD 队列里所有已结束片段并解码，返回本次产出的字幕列表。"""
        captions = []
        while not self._vad.empty():
            segment = self._vad.front
            start = int(segment.start)
            # VAD 片段可能带上还没真正到达的样本，按已接收长度截断。
            samples = np.asarray(segment.samples, dtype=np.float32)[
                : self._received - start
            ]
            self._vad.pop()
            caption = self._decode(samples, start)
            if caption is not None:
                captions.append(caption)
        return captions
