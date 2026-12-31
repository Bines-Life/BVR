"""在母带采样率上只扣除实际导出的前景，背景最后写出。"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from ..audio import MasterAudio
from ..timeline import RenderMode, TimelineClip, TrackKind
from .audio_ops import _resample_to_master
from .types import _RenderedTrack


def master_tracks(
    tracks: Sequence[_RenderedTrack], master: MasterAudio, rate: int, mode: str
) -> Iterator[tuple[_RenderedTrack, np.ndarray, str]]:
    """逐轨重采样，避免同时持有全部原采样率波形。"""
    master = master.processing_reference
    remainder: np.ndarray | None = (
        None
        if mode == "vocal"
        else master.samples.mean(
            axis=1, dtype=np.float64 if mode == "remix" else np.float32
        )
    )
    background = None
    for item in tracks:
        if item.kind == TrackKind.BACKGROUND:
            background = item
            continue
        audio = _resample_to_master(item.audio, rate, master)
        if mode != "remix":
            # 重采样后的数组可以复用。原采样率路径可能仍引用候选音频。
            if np.shares_memory(audio, item.audio):
                if audio.max() > 1 or audio.min() < -1:
                    audio = np.clip(audio, -1.0, 1.0)
            else:
                np.clip(audio, -1.0, 1.0, out=audio)
        # all 的伴奏、动物及环境事件是平行视图。remix 只含独立轨。
        if remainder is not None and (
            mode == "remix" or item.kind in (TrackKind.SPEECH, TrackKind.MUSIC_VOCALS)
        ):
            remainder -= audio
        yield item, audio, "FLOAT" if mode == "remix" else "PCM_24"

    if remainder is None:
        return
    if background is None:
        # 16 kHz 下静音也可能有高频、直流或被候选筛选排除的信号。
        if remainder.max() <= 1e-7 and remainder.min() >= -1e-7:
            return
        background = _RenderedTrack(
            "background",
            TrackKind.BACKGROUND,
            "Background and unassigned remainder",
            np.empty(0, np.float32),
            RenderMode.RESIDUAL_MIX,
            (
                TimelineClip(
                    0, round(master.duration_seconds * 1000), labels=("background",)
                ),
            ),
            notes=("unassigned signal at the original sample rate",),
        )
    # 反相抵消时单独的残差可能超出满幅，逐轨截断会破坏重建关系。
    floating = mode == "remix" or remainder.max() > 1 or remainder.min() < -1
    yield (
        background,
        remainder.astype(np.float32, copy=False),
        "FLOAT" if floating else "PCM_24",
    )
