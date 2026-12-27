"""对连续到达的 16 kHz 单声道 PCM 分块做端点检测，每条录音一路流喵。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from ..timeline import Utterance
from .activity import SemanticActivityGate, SemanticCut

# 流式输入统一按 16 kHz 采样点计数。
_RATE = 16000
# Silero VAD 固定按 512 采样点一帧处理（16 kHz 下约 32 ms）。
_VAD_FRAME = 512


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
    - ``spans``：本块内结束（自然端点、语义安全收口或达到单段上限）的语音段。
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
        semantic_gate: SemanticActivityGate | None = None,
    ) -> None:
        """保存 VAD、解码回调与可选语义门控，并初始化跨块残留缓冲。"""
        if max_speech_seconds is not None and max_speech_seconds <= 0:
            raise ValueError("max_speech_seconds 必须为正数")
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")
        self._vad = detector
        self._decode = decode
        self._offset_ms = offset_ms
        self._semantic_gate = semantic_gate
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
        # VAD 内部采样点 0 对应的流内绝对采样位置；重置 VAD 重放尾随音频后会前移。
        self._vad_base_sample = 0
        # 当前连续语音段在绝对采样点上的起点；自然端点或主动收口后清空。
        self._speech_start: int | None = None
        # 当前连续语音段与整条流累计检测到的语音采样点数，用于 activity 快照。
        self._active_speech_samples = 0
        self._speech_samples = 0
        # 当前活动段已处理过的完整 VAD 帧，语义切点回退时用来重放尾随音频。
        self._segment_frames: deque[tuple[int, np.ndarray]] = deque()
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
        stop = len(chunk) // _VAD_FRAME * _VAD_FRAME
        self._tail = chunk[stop:].copy()
        chunk_start = self._received - len(chunk)
        captions: list[Utterance] = []
        spans: list[SpeechSpan] = []
        for pos in range(0, stop, _VAD_FRAME):
            frame_start = chunk_start + pos
            frame = chunk[pos : pos + _VAD_FRAME]
            captions.extend(
                self._process_frame(frame_start, frame, spans, semantic=True)
            )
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
            self._vad.accept_waveform(
                np.pad(self._tail, (0, _VAD_FRAME - len(self._tail)))
            )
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

    def _process_frame(
        self,
        frame_start: int,
        frame: np.ndarray,
        spans: list[SpeechSpan],
        *,
        semantic: bool,
        count_speech: bool = True,
    ) -> list[Utterance]:
        """处理一个完整 VAD 帧，更新活动状态并返回本次新定稿的字幕喵。

        ``semantic`` 只在实时输入帧上为真。语义切点回退后重放尾随音频时，
        门控已经看过这些样本，不能重复送入；``count_speech`` 为假时不重复累计
        这些样本的语音时长，保证 ``speech_ms`` 始终单调。
        """
        frame_end = frame_start + len(frame)
        self._vad.accept_waveform(frame)
        detected = self._speech_detected()
        semantic_cut: SemanticCut | None = None
        if semantic and self._semantic_gate is not None:
            # 语义门控只看滚动窗口；VAD 当前没有语音段时只更新缓冲，不跑模型。
            semantic_cut = self._semantic_gate.accept(frame, active=detected)
        if detected:
            if self._speech_start is None:
                self._speech_start = frame_start
                self._active_speech_samples = 0
                self._segment_frames.clear()
            self._active_speech_samples += len(frame)
            if count_speech:
                self._speech_samples += len(frame)
            # 复制一份帧数据，避免长期持有调用方整块 PCM 的视图。
            self._segment_frames.append((frame_start, frame.copy()))
            if self._semantic_gate is not None:
                # 只需要保留可能被语义切点回退重放的最近一段音频，避免长流无限占用内存。
                keep_from = (
                    frame_end
                    - self._semantic_gate.max_trailing_samples
                    - _VAD_FRAME
                )
                while self._segment_frames and self._segment_frames[0][0] < keep_from:
                    self._segment_frames.popleft()
        elif self._speech_start is not None:
            spans.append(
                SpeechSpan(
                    self._sample_to_ms(self._speech_start),
                    self._sample_to_ms(frame_start),
                )
            )
            self._speech_start = None
            self._active_speech_samples = 0
            self._segment_frames.clear()
        # 每喂一帧就立刻排空，不然内部队列会越积越多喵。
        captions = self._drain() if not self._vad.empty() else []
        if detected and self._speech_start is not None:
            if semantic_cut is not None:
                # 回退到安全窗内的整帧边界收口；切点之后的音频交给新 VAD 状态重放。
                cut_sample = frame_end - semantic_cut.trailing_samples
                cut_sample = max(0, cut_sample)
                cut_sample -= cut_sample % _VAD_FRAME
                cut_sample = max(self._speech_start, min(frame_end, cut_sample))
                captions.extend(self._cut_active_segment(cut_sample, spans))
            elif self._should_force_cut(detected, frame_end):
                # 持续语音或持续背景声下 Silero 不会自己结束这一段，达到单段上限
                # 就主动 flush 收口并立刻解码，别让整条流一直被同一段占着喵。
                captions.extend(self._cut_active_segment(frame_end, spans))
        return captions

    def _cut_active_segment(
        self, cut_sample: int, spans: list[SpeechSpan]
    ) -> list[Utterance]:
        """在指定采样点收口当前 VAD 段，必要时重放尾随音频喵。

        语义切点会回退到安全窗结束处，因此当前 VAD 已经吃进了切点之后的音频。
        先按切点截断并解码旧段，再把尾随整帧交给重置后的 VAD 重新判定，这样既
        不会把新说话起音切进旧段，也不会丢掉这段音频。当前语音段和本块活动区间
        按重放后的逐帧结果重建。
        """
        if self._speech_start is None:
            return []
        speech_start = self._speech_start
        trailing = [
            (start, frame)
            for start, frame in self._segment_frames
            if start >= cut_sample
        ]
        self._vad.flush()
        spans.append(
            SpeechSpan(
                self._sample_to_ms(speech_start),
                self._sample_to_ms(cut_sample),
            )
        )
        self._speech_start = None
        self._active_speech_samples = 0
        captions = self._drain(limit_sample=cut_sample)
        if trailing:
            self._segment_frames.clear()
            self._vad.reset()
            self._vad_base_sample = cut_sample
            for frame_start, frame in trailing:
                captions.extend(
                    self._process_frame(
                        frame_start,
                        frame,
                        spans,
                        semantic=False,
                        count_speech=False,
                    )
                )
        else:
            self._segment_frames.clear()
        if self._semantic_gate is not None:
            self._semantic_gate.reset_segment()
        return captions

    def _drain(self, limit_sample: int | None = None) -> list[Utterance]:
        """取出 VAD 队列里所有已结束片段并解码，返回本次产出的字幕列表。"""
        captions = []
        end_limit = (
            self._received
            if limit_sample is None
            else min(self._received, limit_sample)
        )
        while not self._vad.empty():
            segment = self._vad.front
            start = self._vad_base_sample + int(segment.start)
            samples = np.asarray(segment.samples, dtype=np.float32)
            # VAD 片段可能带上还没真正到达的样本，按已接收长度和切点截断。
            available = min(len(samples), max(0, end_limit - start))
            self._vad.pop()
            if available <= 0:
                continue
            caption = self._decode(samples[:available], start)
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
