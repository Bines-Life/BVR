"""借助 PyAV 自带 FFmpeg 做跨平台媒体容器解码喵。"""

from __future__ import annotations

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AudioLoadError

# 时间戳不可信，不能让很短的文件仅凭两个包就分配数小时的静音。
_MAX_GAP_BYTES = 128 * 1024**2


class _FrameClock:
    """只在格式和时基连续的解码帧之间补空档，第一帧本身为零点。"""

    def __init__(self, rate: int):
        self.rate = rate
        self._tick = Fraction(0)
        self._origin = 0
        self._elapsed = 0
        self._silence = 0
        self._last_gap = 0
        self._small_gap = 0
        self._trend = Fraction(0)
        self._stamp: int | None = None
        self._length = 0

    def adjustment(
        self, pts: int | None, time_base: Fraction | None, samples: int
    ) -> int:
        """正值是候选空档，负值撤回同一段时钟中被后续时间戳否定的空档。"""
        if pts is None or time_base is None or time_base <= 0:
            self._stamp = None
            return 0

        tick = time_base * self.rate
        delta = 0
        if self._stamp is None or tick != self._tick:
            self._origin, self._elapsed, self._silence = pts, 0, 0
            self._trend, self._small_gap = Fraction(0), 0
        else:
            # 两个端点各自最多半格取整误差。单次跳跃与相对于段首的累计
            # 位移同时核验，避免粗时间基的取整或恢复时钟的抖动积成静音。
            jitter = max(Fraction(1), tick)
            jump = (pts - self._stamp) * tick - self._length
            drift = round((pts - self._origin) * tick) - self._elapsed
            if pts < self._stamp or (pts == self._stamp and self._length > jitter):
                # 不跨回绕、重复或逆序时间戳估计空档。若刚刚的孤立大跳
                # 随即返回原时钟，则连这一个尚未证实的候选也一起撤销。
                self._stamp = None
                if self._last_gap and abs(drift + self._last_gap) <= jitter:
                    return -self._last_gap
                return 0
            # 若录制端先对每包时长取整再累加，钟差会持续同向增长。
            # 留出首尾量化和一次反摆的余量，连续偏离超过三格时重定零点。
            # 不足一整包的突跳仍可能被多次小回摆抵消，暂不锁定它。
            if abs(jump) > jitter:
                self._trend = Fraction(0)
            elif self._trend * jump >= 0:  # 时长恰好对齐整格也不会改变偏差方向。
                self._trend += jump
            else:
                self._trend = jump
            if (
                abs(self._trend) > 3 * jitter
                and (abs(drift) > jitter or not self._silence)
                and not self._small_gap
            ):
                self._origin, self._elapsed, self._silence = pts, 0, 0
            elif drift < -jitter and self._silence:
                # 即使每次只回摆一个时钟刻度，累计提前也会否定之前的补帧。
                # 最多撤回本段已经记下的静音，不能删源录音。
                delta = max(drift, -self._silence)
            elif jump > jitter and drift > jitter:
                # 已有同向缓慢漂移时，只填这次明确的间隙。
                delta = drift if drift <= jump + jitter + 1 else round(jump)
        if delta > 0:
            unresolved = self._small_gap + delta
            self._small_gap = unresolved if unresolved < self._length else 0
        elif delta < 0:
            self._small_gap = max(0, self._small_gap + delta)
        self._stamp, self._tick, self._length = pts, tick, samples
        self._elapsed += samples + delta
        self._silence += delta
        self._last_gap = max(delta, 0)
        return delta


def _record_gap(gaps: list[tuple[int, int]], index: int, delta: int) -> None:
    """按时间顺序记录插入位置，回摆先冲销离它最近的空档。"""
    if delta > 0:
        gaps.append((index, delta))
    while delta < 0:
        at, length = gaps.pop()
        delta += length
        if delta > 0:
            gaps.append((at, delta))


def _apply_gaps(
    chunks: list[np.ndarray], gaps: list[tuple[int, int]], rate: int, channels: int
) -> list[np.ndarray]:
    if not gaps:
        return chunks
    # 低采样率的输入会展开到 16 kHz 分析缓冲。分配任何空档前先检查累计大小。
    total = sum(length for _, length in gaps)
    analysis = (total * 16000 + rate - 1) // rate
    if max(analysis, total * channels) * np.dtype(np.float32).itemsize > _MAX_GAP_BYTES:
        raise AudioLoadError("媒体音轨时间戳空档过大，无法安全填充静音")
    padded = []
    previous = 0
    for index, length in gaps:
        padded.extend(chunks[previous:index])
        padded.append(np.broadcast_to(np.float32(0), (length, channels)))
        previous = index
    padded.extend(chunks[previous:])
    return padded


def _append_audio_frames(frames: list[Any], chunks: list[np.ndarray]) -> None:
    """把 PyAV 输出帧转成 ``(samples, channels)`` 的 float32 数组追加进列表喵。

    PyAV 的 ``to_ndarray`` 给的是 ``(channels, samples)``，所以要转置；空帧或
    形状异常的帧直接跳过。
    """
    for frame in frames:
        array = frame.to_ndarray()
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            continue
        chunks.append(np.ascontiguousarray(array.T, dtype=np.float32))


def _is_default_stream(stream: Any, av_module: Any) -> bool:
    """判断音频流是否带 FFmpeg 的 default disposition 标记喵。"""
    # Disposition 是 IntFlag，具名成员在任何实例上都可见，所以直接按位与判断。
    return bool(int(stream.disposition) & int(av_module.stream.Disposition.default))


def _can_invert_frame(frame: Any) -> bool:
    """普通帧可直接在 float32 校验。高精度帧须先排除被 fltp 舍入的通道差异。"""
    if frame.layout.nb_channels != 2:
        return False
    fmt = frame.format.name
    if fmt in ("u8", "u8p", "s16", "s16p", "flt", "fltp"):
        return True
    if fmt not in ("s32", "s32p", "dbl", "dblp"):
        return False
    raw = frame.to_ndarray()
    left, right = raw if frame.format.is_planar else raw.reshape(-1, 2).T
    # float64 可精确表示 int32，并且取负不会在 INT_MIN 溢出。
    return bool(np.array_equal(np.negative(left, dtype=np.float64), right))


def decode_media(source: Path | bytes) -> tuple[np.ndarray, int]:
    """把默认音频流解码成连续的 float32 PCM。

    返回数组形状为 ``(samples, channels)``，保留源采样率与声道布局，视频流
    直接忽略。PyAV 为各支持的操作系统都打包了 FFmpeg 库，所以 macOS、Linux、
    Windows 上不用外部可执行文件就能解同样的格式喵。
    """
    samples, rate, _ = decode_media_channels(source)
    return samples, rate


def decode_media_channels(source: Path | bytes) -> tuple[np.ndarray, int, bool | None]:
    """保留原声道。返回 False 排除反相，None 表示还需在解码结果上验证整段录音。"""
    try:
        import av
    except (ImportError, OSError) as exc:  # pragma: no cover - 包依赖，正常安装不会触发
        raise AudioLoadError("缺少媒体解码依赖 PyAV，请重新安装 BVR") from exc

    opened: str | BytesIO
    opened = BytesIO(source) if isinstance(source, bytes) else str(source)
    try:
        container: Any = av.open(opened)
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise AudioLoadError("无法解析媒体容器") from exc

    target_rate = 0
    may_invert = True
    try:
        with container:
            audio_streams = list(container.streams.audio)
            if not audio_streams:
                raise AudioLoadError("媒体不包含音频流")
            # 优先选带 default 标记的音轨，没有就退回第一条。
            stream = next(
                (item for item in audio_streams if _is_default_stream(item, av)),
                audio_streams[0],
            )
            chunks: list[np.ndarray] = []
            target_layout: Any = None
            resampler: Any = None
            input_signature: tuple[str, str, int] | None = None
            clock: _FrameClock | None = None
            gaps: list[tuple[int, int]] = []
            for frame in container.decode(stream):
                if frame.samples <= 0:
                    continue
                if target_layout is None:
                    # 以第一帧的采样率和声道布局为准，后续统一重采样到这个格式。
                    target_rate = int(frame.sample_rate or 0)
                    if target_rate <= 0:
                        raise AudioLoadError("音轨缺少有效采样率")
                    target_layout = frame.layout
                    if int(target_layout.nb_channels) <= 0:
                        raise AudioLoadError("音轨缺少有效声道布局")
                # 帧格式/布局/采样率中途变了就得重建 resampler，先把旧缓冲冲干净。
                signature = (
                    str(frame.format.name),
                    str(frame.layout.name),
                    int(frame.sample_rate or 0),
                )
                if signature != input_signature:
                    if resampler is not None:
                        # 布局、帧格式或采样率中途变化时不能证明录音全程同源。
                        may_invert = False
                        _append_audio_frames(resampler.resample(None), chunks)
                    resampler = av.AudioResampler(
                        format="fltp",
                        layout=target_layout,
                        rate=target_rate,
                    )
                    input_signature = signature
                    # 变采样率时重采样器可能跨帧缓存，不能把空档直接插到输出缓冲。
                    clock = (
                        _FrameClock(target_rate)
                        if signature[2] == target_rate
                        else None
                    )
                if clock is not None:
                    delta = clock.adjustment(frame.pts, frame.time_base, frame.samples)
                    if delta:
                        _record_gap(gaps, len(chunks), delta)
                may_invert = may_invert and _can_invert_frame(frame)
                _append_audio_frames(resampler.resample(frame), chunks)
            # 传入 None 表示 flush，把重采样器里残余的样本吐出来。
            if resampler is not None:
                _append_audio_frames(resampler.resample(None), chunks)
    except AudioLoadError:
        raise
    except (av.FFmpegError, EOFError, OSError, ValueError) as exc:
        raise AudioLoadError(f"解码失败：{exc}") from exc

    if not chunks:
        raise AudioLoadError("媒体音轨为空")
    data = np.vstack(_apply_gaps(chunks, gaps, target_rate, chunks[0].shape[1]))
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise AudioLoadError("媒体音轨为空")
    return data, target_rate, None if may_invert else False
