"""Cross-platform media-container decoding through PyAV's bundled FFmpeg."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AudioLoadError


def _append_audio_frames(frames: list[Any], chunks: list[np.ndarray]) -> None:
    for frame in frames:
        array = frame.to_ndarray()
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            continue
        chunks.append(np.ascontiguousarray(array.T, dtype=np.float32))


def _is_default_stream(stream: Any, av_module: Any) -> bool:
    # Disposition is an IntFlag; the named member is always visible on instances.
    return bool(int(stream.disposition) & int(av_module.stream.Disposition.default))


def decode_media(source: Path | bytes) -> tuple[np.ndarray, int]:
    """Decode the default audio stream to contiguous float32 PCM.

    The returned array has shape ``(samples, channels)`` and keeps the source
    sample rate and channel layout. Video streams are ignored. PyAV bundles
    FFmpeg libraries for every supported operating system, so the same media
    formats decode on macOS, Linux, and Windows without external executables.
    """
    try:
        import av
    except (ImportError, OSError) as exc:  # pragma: no cover - package dependency
        raise AudioLoadError("缺少媒体解码依赖 PyAV，请重新安装 BVR") from exc

    opened: str | BytesIO
    opened = BytesIO(source) if isinstance(source, bytes) else str(source)
    try:
        container: Any = av.open(opened)
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise AudioLoadError("无法解析媒体容器") from exc

    target_rate = 0
    try:
        with container:
            audio_streams = list(container.streams.audio)
            if not audio_streams:
                raise AudioLoadError("媒体不包含音频流")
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
                    target_rate = int(frame.sample_rate or 0)
                    if target_rate <= 0:
                        raise AudioLoadError("音轨缺少有效采样率")
                    target_layout = frame.layout
                    if int(target_layout.nb_channels) <= 0:
                        raise AudioLoadError("音轨缺少有效声道布局")
                signature = (
                    str(frame.format.name),
                    str(frame.layout.name),
                    int(frame.sample_rate or 0),
                )
                if signature != input_signature:
                    if resampler is not None:
                        _append_audio_frames(resampler.resample(None), chunks)
                    resampler = av.AudioResampler(
                        format="fltp",
                        layout=target_layout,
                        rate=target_rate,
                    )
                    input_signature = signature
                _append_audio_frames(resampler.resample(frame), chunks)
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
    return data, target_rate
