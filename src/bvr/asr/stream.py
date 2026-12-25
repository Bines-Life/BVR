"""对连续到达的 16 kHz 单声道 PCM 分块做端点检测，每条录音一路流喵。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from ..timeline import Utterance

# 流式输入统一按 16 kHz 采样点计数。
_RATE = 16000


@dataclass(frozen=True)
class SpeechSpan:
    """一段连续语音在母带上的毫秒区间喵。"""

    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class SpeechActivity:
    """最近一次 accept/flush 后的流式语音活动快照喵。

    - ``speech_detected``：块结束时 VAD 是否仍判定在语音中。
    - ``started_ms``：当前仍在持续的语音段起点；不在语音中时为 ``None``。
    - ``active_ms``：当前语音段已持续的毫秒数。
    - ``spans``：本块内结束（自然端点或达到单段上限强制收口）的语音段。
    - ``speech_ms``：本流累计检测到的语音毫秒数，按逐帧 VAD 判定统计。
    """

    speech_detected: bool = False
    started_ms: int | None = None
    active_ms: int = 0
    spans: tuple[SpeechSpan, ...] = ()
    speech_ms: int = 0

    @property
    def contains_speech(self) -> bool:
        """本块内是否检测到语音，包含仍在持续的语音喵。"""
        return self.speech_detected or bool(self.spans)


class TranscriptionStream:
    """单生产者流式转写；每条被接受的字幕都是定稿，只会输出一次喵。"""

    def __init__(
        self,
        detector: sherpa_onnx.VoiceActivityDetector,
        decode: Callable[[np.ndarray, int], Utterance | None],
        *,
        max_speech_seconds: float | None = None,
        offset_ms: int = 0,
    ) -> None:
        """保存 VAD 检测器与解码回调，并初始化跨块残留缓冲和接收计数。"""
        if max_speech_seconds is not None and max_speech_seconds <= 0:
            raise ValueError("max_speech_seconds 必须为正数")
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")
        self._vad = detector
        self._decode = decode
        self._offset_ms = offset_ms
        # Silero 的 max_speech_duration 在持续语音上不会主动收口，这里按同一上限
        # 做硬切，保证背景声一直不停时也能在有限时间内产出定稿字幕喵。
        self._max_speech_samples = (
            None
            if max_speech_seconds is None
            else max(1, round(max_speech_seconds * _RATE))
        )
        # 不足 512 采样点的尾巴留到下一块再拼，VAD 只吃 512 的整数倍。
        self._tail = np.empty(0, dtype=np.float32)
        # 已接收的总采样点数，用来按绝对位置裁剪 VAD 返回的片段。
        self._received = 0
        # 当前连续语音段在绝对采样点上的起点；VAD 端点或强制收口后清空。
        self._speech_start: int | None = None
        # 当前连续语音段与整条流累计检测到的语音采样点数，用于 activity 快照。
        self._active_speech_samples = 0
        self._speech_samples = 0
        self._activity = SpeechActivity()
        self._closed = False

    @property
    def activity(self) -> SpeechActivity:
        """最近一次 accept/flush 后的流式语音活动快照喵。"""
        return self._activity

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
        chunk_start = self._received - len(chunk)
        captions = []
        spans: list[SpeechSpan] = []
        for pos in range(0, stop, 512):
            frame_start = chunk_start + pos
            frame_end = frame_start + 512
            self._vad.accept_waveform(chunk[pos : pos + 512])
            detected = self._speech_detected()
            if detected:
                if self._speech_start is None:
                    self._speech_start = frame_start
                    self._active_speech_samples = 0
                self._active_speech_samples += 512
                self._speech_samples += 512
            elif self._speech_start is not None:
                spans.append(
                    SpeechSpan(
                        self._sample_to_ms(self._speech_start),
                        self._sample_to_ms(frame_start),
                    )
                )
                self._speech_start = None
                self._active_speech_samples = 0
            # 每喂一帧就立刻排空，不然内部队列会越积越多喵。
            if not self._vad.empty():
                captions.extend(self._drain())
            if (
                self._should_force_cut(detected, frame_end)
                and self._speech_start is not None
            ):
                # 持续语音或持续背景声下 Silero 不会自己结束这一段，达到单段上限
                # 就主动 flush 收口并立刻解码，别让整条流一直被同一段占着喵。
                speech_start = self._speech_start
                self._vad.flush()
                spans.append(
                    SpeechSpan(
                        self._sample_to_ms(speech_start),
                        self._sample_to_ms(frame_end),
                    )
                )
                self._speech_start = None
                self._active_speech_samples = 0
                captions.extend(self._drain())
        self._activity = SpeechActivity(
            speech_detected=self._speech_start is not None,
            started_ms=(
                None
                if self._speech_start is None
                else self._sample_to_ms(self._speech_start)
            ),
            active_ms=round(self._active_speech_samples * 1000 / _RATE),
            spans=tuple(spans),
            speech_ms=round(self._speech_samples * 1000 / _RATE),
        )
        return tuple(captions)

    def flush(self) -> tuple[Utterance, ...]:
        """结束录音并冲刷 VAD，把没有尾部静音收尾的语音也吐出来；重复调用返回空元组。"""
        if self._closed:
            return ()
        self._closed = True
        spans: list[SpeechSpan] = []
        if self._speech_start is not None:
            spans.append(
                SpeechSpan(
                    self._sample_to_ms(self._speech_start),
                    self._sample_to_ms(self._received),
                )
            )
        self._speech_start = None
        self._active_speech_samples = 0
        if len(self._tail):
            # 残留尾巴右侧补零凑满一帧再送进 VAD。
            self._vad.accept_waveform(np.pad(self._tail, (0, 512 - len(self._tail))))
        self._vad.flush()
        captions = tuple(self._drain())
        self._activity = SpeechActivity(
            speech_detected=False,
            started_ms=None,
            active_ms=0,
            spans=tuple(spans),
            speech_ms=round(self._speech_samples * 1000 / _RATE),
        )
        return captions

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

    def _speech_detected(self) -> bool:
        """读取 VAD 当前帧是否在语音中；不支持逐帧状态的实现按无语音处理喵。"""
        detector = getattr(self._vad, "is_speech_detected", None)
        return callable(detector) and detector() is True

    def _sample_to_ms(self, sample: int) -> int:
        """把流内绝对采样点换算成带 offset 的母带毫秒喵。"""
        return self._offset_ms + round(sample * 1000 / _RATE)

    def _should_force_cut(self, detected: bool, frame_end: int) -> bool:
        """当前语音段是否已经达到流式上限，需要强制收口喵。"""
        if (
            not detected
            or self._max_speech_samples is None
            or self._speech_start is None
        ):
            return False
        return frame_end - self._speech_start >= self._max_speech_samples
