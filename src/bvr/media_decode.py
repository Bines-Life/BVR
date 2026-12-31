"""借助 PyAV 自带 FFmpeg 做跨平台媒体容器解码喵。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AudioLoadError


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
    data = np.vstack(chunks)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise AudioLoadError("媒体音轨为空")
    return data, target_rate, None if may_invert else False
