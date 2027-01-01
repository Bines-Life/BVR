"""对连续到达的 16 kHz 单声道 PCM 分块做端点检测，每条录音一路流喵。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import SupportsIndex

import numpy as np
import sherpa_onnx

from .._audio_clock import offset_millis, seconds
from .._options import boolean
from ..timeline import Utterance
from ._onset import OnsetHistory
from ._stream_gain import LevelDetector
from .activity import SemanticActivityGate, SemanticCut

# 流式输入统一按 16 kHz 采样点计数。
_RATE = 16000
# Silero VAD 固定按 512 采样点一帧处理（16 kHz 下约 32 ms）。
_VAD_FRAME = 512
# 原生 VAD 硬切后用约 1 秒的已解码音频重建状态，覆盖默认起音和静音确认时长。
_VAD_CONTEXT_FRAMES = 32
_Decode = Callable[[np.ndarray, int], Utterance | None]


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
        decode: _Decode,
        *,
        max_speech_seconds: float | None = None,
        offset_ms: SupportsIndex = 0,
        semantic_gate: SemanticActivityGate | None = None,
        decode_at_limit: _Decode | None = None,
        recover_onset: bool = False,
    ) -> None:
        """初始化逐流状态。

        可选的 decode_at_limit 只替代硬切时的解码，收到相同的真实采样。
        直接构造时默认按检测器原样解码，recover_onset 可为自然端点补回起音。
        """
        self._onset = (
            OnsetHistory(_VAD_CONTEXT_FRAMES)
            if boolean(recover_onset, "recover_onset")
            else None
        )
        if max_speech_seconds is not None:
            max_speech_seconds = seconds(max_speech_seconds, "max_speech_seconds")
            if max_speech_seconds <= 0:
                raise ValueError("max_speech_seconds 必须为正数")
        self._vad = detector
        self._decode = decode
        self._decode_at_limit = decode_at_limit
        self._offset_ms = offset_millis(offset_ms)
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
        # Silero 确认发声时会回看若干帧，实际解码起点可能早于活动起点。
        self._decode_start = 0
        self._decoded_until = 0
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
        if chunk.dtype.kind == "i" and chunk.dtype.itemsize == 2:
            # int16 除以 32768 归一到 [-1, 1)，和浮点输入的约定一致。
            chunk = chunk.astype(np.float32) / 32768.0
        elif np.issubdtype(chunk.dtype, np.floating):
            # 宽浮点可能在转成 float32 时溢出，统一由下方的有限性校验拒绝。
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                chunk = np.ascontiguousarray(chunk, dtype=np.float32)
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
        if len(self._tail):
            # 补零只用于满足 VAD 的窗长，活动和字幕都只覆盖真实收到的采样。
            if self._onset is not None:
                self._onset.append(self._received - len(self._tail), self._tail)
            self._vad.accept_waveform(
                np.pad(self._tail, (0, _VAD_FRAME - len(self._tail)))
            )
            self._update_activity(
                self._received - len(self._tail),
                self._received,
                self._speech_detected(),
                spans,
            )
        self._end_activity(self._received, spans)
        self._vad.flush()
        captions = tuple(self._drain(natural=True))
        if isinstance(self._vad, LevelDetector):
            self._vad = self._vad.native
        if self._onset is not None:
            self._onset.clear()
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
        if self._onset is not None:
            self._onset.append(frame_start, frame)
        self._vad.accept_waveform(frame)
        detected = self._speech_detected()
        semantic_cut: SemanticCut | None = None
        if semantic and self._semantic_gate is not None:
            # 语义门控只看滚动窗口；VAD 当前没有语音段时只更新缓冲，不跑模型。
            semantic_cut = self._semantic_gate.accept(frame, active=detected)
        self._update_activity(
            frame_start, frame_end, detected, spans, count_speech=count_speech
        )
        if detected and self._semantic_gate is not None:
            # 只有语义回退需要重放音频；不要长期持有调用方大块 PCM 的视图。
            self._segment_frames.append((frame_start, frame.copy()))
            keep_from = (
                frame_end - self._semantic_gate.max_trailing_samples - _VAD_FRAME
            )
            while self._segment_frames and self._segment_frames[0][0] < keep_from:
                self._segment_frames.popleft()
        # 一次 accept 可能包含许多帧，不能让 VAD 的补齐样本越过当前处理位置。
        captions = self._drain(limit_sample=frame_end, natural=True)
        if detected and self._speech_start is not None:
            if semantic_cut is not None:
                # 回退到安全窗内的整帧边界收口；切点之后的音频交给新 VAD 状态重放。
                cut_sample = frame_end - semantic_cut.trailing_samples
                cut_sample = max(0, cut_sample)
                cut_sample -= cut_sample % _VAD_FRAME
                cut_sample = max(self._speech_start, min(frame_end, cut_sample))
                captions.extend(self._cut_active_segment(cut_sample, spans))
            elif (
                self._max_speech_samples is not None
                and frame_end + _VAD_FRAME - self._decode_start
                > self._max_speech_samples
            ):
                # 再收一整帧就会超过上限。在当前帧末收口。
                captions.extend(
                    self._cut_active_segment(frame_end, spans, at_limit=True)
                )
        return captions

    def _update_activity(
        self,
        start: int,
        end: int,
        detected: bool,
        spans: list[SpeechSpan],
        *,
        count_speech: bool = True,
    ) -> None:
        """按逐帧 VAD 判定统计真实采样数，重放帧不重复累计。"""
        if not detected:
            self._end_activity(start, spans)
            return
        if self._speech_start is None:
            self._speech_start = start
            self._decode_start = start
            if self._max_speech_samples is not None or self._onset is not None:
                # 原生 current_segment 会复制整段样本，只在起音时查询一次。
                segment = getattr(self._vad, "current_segment", None)
                onset = getattr(segment, "start", None)
                if isinstance(onset, (int, np.integer)):
                    self._decode_start = max(
                        self._decoded_until, self._vad_base_sample + int(onset)
                    )
            if self._onset is not None:
                self._onset.remember(self._decode_start)
        self._active_speech_samples += end - start
        if count_speech:
            self._speech_samples += end - start

    def _end_activity(self, end: int, spans: list[SpeechSpan]) -> None:
        """关闭当前活动区间，并释放其语义回退缓冲。"""
        if self._speech_start is None:
            return
        spans.append(
            SpeechSpan(self._sample_to_ms(self._speech_start), self._sample_to_ms(end))
        )
        self._speech_start = None
        self._active_speech_samples = 0
        self._segment_frames.clear()

    def _cut_active_segment(
        self, cut_sample: int, spans: list[SpeechSpan], *, at_limit: bool = False
    ) -> list[Utterance]:
        """在指定采样点收口当前 VAD 段，必要时重放尾随音频喵。

        语义切点会回退到安全窗结束处，因此当前 VAD 已经吃进了切点之后的音频。
        先按切点截断并解码旧段，再把尾随整帧交给重置后的 VAD 重新判定，这样既
        不会把新说话起音切进旧段，也不会丢掉这段音频。当前语音段和本块活动区间
        按重放后的逐帧结果重建。
        """
        if self._speech_start is None:
            return []
        trailing = [
            (start, frame)
            for start, frame in self._segment_frames
            if start >= cut_sample
        ]
        self._vad.flush()
        self._end_activity(cut_sample, spans)
        # 增益层只改变检测电平。原生 flush 后仍需重置和预热。
        native = self._vad.native if isinstance(self._vad, LevelDetector) else self._vad
        captions = self._drain(
            limit_sample=cut_sample,
            at_limit=at_limit,
            restart_native=not trailing
            and isinstance(native, sherpa_onnx.VoiceActivityDetector),
        )
        if self._onset is not None:
            # 已消费的上下文只用于预热 VAD，不能作为新段的起音。
            self._onset.clear()
        if trailing:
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
        if self._semantic_gate is not None:
            self._semantic_gate.reset_segment()
        return captions

    def _drain(
        self,
        limit_sample: int | None = None,
        *,
        natural: bool = False,
        restart_native: bool = False,
        at_limit: bool = False,
    ) -> list[Utterance]:
        """解码已结束片段。主动收口后可用末尾若干帧恢复原生检测器状态。"""
        captions = []
        context: np.ndarray | None = None
        end_limit = (
            self._received
            if limit_sample is None
            else min(self._received, limit_sample)
        )
        while not self._vad.empty():
            segment = self._vad.front
            start = self._vad_base_sample + int(segment.start)
            samples = np.asarray(segment.samples, dtype=np.float32)
            self._vad.pop()
            # 新段的回看范围可能与上一段相交。只解码尚未消费的真实采样。
            consumed = self._decoded_until
            first = max(start, consumed)
            end = min(start + len(samples), end_limit)
            if end <= first:
                continue
            self._decoded_until = end
            if restart_native and end == end_limit:
                stop = end - start
                keep = min(stop // _VAD_FRAME, _VAD_CONTEXT_FRAMES) * _VAD_FRAME
                context = samples[stop - keep : stop]
            # 无 current_segment 的实现、确认延迟大于上限或上限不足一帧时，
            # 单个 VAD 片段也可能超长。均分可以避免把余数单独切成极短片段。
            length = end - first
            limit = self._max_speech_samples or length
            parts = (length + limit - 1) // limit
            for i in range(parts):
                left = first + i * length // parts
                right = first + (i + 1) * length // parts
                # 只有完整抵达上限的最后一个窗口才是硬切。自然端点、语义回退、
                # flush 及确认过晚产生的额外分片都按普通窗口解码。
                decode = self._decode
                if (
                    at_limit
                    and self._decode_at_limit is not None
                    and parts == 1
                    and right == end_limit
                    and right - left + _VAD_FRAME > limit
                ):
                    decode = self._decode_at_limit
                window = samples[left - start : right - start]
                if natural and parts == 1 and self._onset is not None:
                    window, left = self._onset.extend(
                        window, left, consumed, self._max_speech_samples
                    )
                caption = decode(window, left)
                if caption is not None:
                    captions.append(caption)
        if restart_native:
            # sherpa-onnx 2.0.4 在静音待确认时 flush 会清空波形，却仍记着旧端点。
            # 继续喂帧会让下一个自然端点从环形缓冲区读取负长度。重置后用刚
            # 解码的音频预热，避免在连续讲话中丢起音；不重复送入门控或计时。
            self._vad.reset()
            self._vad_base_sample = end_limit
            if context is not None:
                self._vad_base_sample -= len(context)
                for pos in range(0, len(context), _VAD_FRAME):
                    self._vad.accept_waveform(context[pos : pos + _VAD_FRAME])
                    while not self._vad.empty():
                        self._vad.pop()
        return captions

    def _speech_detected(self) -> bool:
        """读取 VAD 当前帧是否在语音中；不支持逐帧状态的实现按无语音处理喵。"""
        detector = getattr(self._vad, "is_speech_detected", None)
        return callable(detector) and detector() is True

    def _sample_to_ms(self, sample: int) -> int:
        """把流内绝对采样点换算成带 offset 的母带毫秒喵。"""
        return self._offset_ms + round(sample * 1000 / _RATE)
