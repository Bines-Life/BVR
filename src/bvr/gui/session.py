"""Load aligned audition buffers and compute their time-frequency overviews."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import rfft

from ..audio import _resample, load_master_audio
from ..timeline import TrackKind


@dataclass(frozen=True)
class Lane:
    name: str
    kind: TrackKind
    samples: np.ndarray  # (frames, channels) at the monitor rate
    spectrum: np.ndarray  # high frequencies at the top, time left to right


@dataclass(frozen=True)
class Session:
    name: str
    source: Path  # original file or project manifest
    rate: int  # original sample rate, for display
    channels: int
    lanes: tuple[Lane, ...]  # master first
    project: Path | None = None


def spectrogram(samples: np.ndarray, rate: int) -> np.ndarray:
    """Pool Hann-window FFT magnitudes into a bounded log-frequency overview."""
    fft_size = max(256, 2 ** round(np.log2(rate * 0.032)))
    hop = fft_size // 2
    windows = (len(samples) + hop - 1) // hop
    width = min(2048, windows)
    # Max-pool frequency bands and time bins so short sounds survive at any zoom.
    bands = np.unique(np.geomspace(1, fft_size // 2 + 1, 81).astype(int)) - 1
    overview = np.zeros((width, len(bands)), dtype=np.float32)
    window = np.hanning(fft_size).astype(np.float32)
    for start in range(0, windows, 256):
        stop = min(start + 256, windows)
        first = start * hop - hop
        last = (stop - 1) * hop + hop
        chunk = samples[max(0, first) : min(last, len(samples))]
        chunk = np.pad(chunk, ((max(0, -first), max(0, last - len(samples))), (0, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(chunk, fft_size, axis=0)[
            ::hop
        ]
        spectra = np.abs(rfft(frames * window, axis=-1)).max(axis=1)
        energy = np.maximum.reduceat(spectra, bands, axis=1)
        bins = np.arange(start, stop) * width // windows
        np.maximum.at(overview, bins, energy)
    db = 20 * np.log10(np.maximum(overview * (2 / window.sum()), 1e-8))
    return np.ascontiguousarray(
        np.clip((db.T[::-1] + 80) / 80, 0, 1) * 255, dtype=np.uint8
    )


_NAMES = {
    TrackKind.MASTER: "输入音频",
    TrackKind.BACKGROUND: "背景",
    TrackKind.MUSIC: "伴奏",
    TrackKind.MUSIC_VOCALS: "歌声",
    TrackKind.ANIMAL: "动物声",
    TrackKind.ENVIRONMENT: "环境音",
}


def load_session(path: Path, monitor_rate: int) -> Session:
    if path.is_dir():
        path = path / "timeline.json"
    project = None
    name = path.name
    files = [("输入音频", TrackKind.MASTER, path)]
    if path.suffix.lower() == ".json":
        project = path.parent.resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != "bvr.timeline.v1"
        ):
            raise ValueError("请选择 BVR 的 timeline.json")
        name = str(manifest.get("source_name") or project.name)
        files = []
        for track in manifest["tracks"]:
            if not isinstance(track, dict):
                raise TypeError("工程轨道信息无效")
            kind = TrackKind(track["kind"])
            file = (project / track["file"]).resolve()
            if not file.is_relative_to(project):
                raise ValueError("轨道文件位于工程目录之外")
            label = str(track.get("display_name") or _NAMES.get(kind) or track["label"])
            if kind == TrackKind.SPEECH and label.startswith("Speaker "):
                label = label.replace("Speaker ", "说话人 ", 1)
            files.append((label, kind, file))
        if sum(kind == TrackKind.MASTER for _, kind, _ in files) != 1:
            raise ValueError("工程需要一条输入母带")
        files.sort(key=lambda item: item[1] != TrackKind.MASTER)

    lanes: list[Lane] = []
    native_rate = channels = frames = 0
    for label, kind, file in files:
        audio = load_master_audio(file)
        if not audio.frame_count:
            raise ValueError(f"空音轨：{file.name}")
        if not lanes:
            native_rate, channels, frames = (
                audio.sample_rate,
                audio.channels,
                audio.frame_count,
            )
        elif (audio.sample_rate, audio.frame_count) != (native_rate, frames):
            raise ValueError(f"音轨与母带未对齐：{file.name}")
        samples = audio.samples
        if audio.channels > 2:
            samples = samples.mean(axis=1, keepdims=True)
        samples = _resample(samples, audio.sample_rate, monitor_rate)
        lanes.append(Lane(label, kind, samples, spectrogram(samples, monitor_rate)))
    return Session(name, path, native_rate, channels, tuple(lanes), project)
