"""加载对齐好的试听缓冲区，并计算它们的时频总览图喵。"""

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
    """界面里的一条音轨：显示名、轨道类型、监听采样率下的波形和频谱图喵。"""

    name: str
    kind: TrackKind
    samples: np.ndarray  # 形状 (frames, channels)，已重采样到监听采样率
    spectrum: np.ndarray  # 纵轴高频在上，横轴时间从左到右的频谱总览


@dataclass(frozen=True)
class Session:
    """一次打开的试听会话：原始文件或工程的信息加上全部 lane，母带排在第一条喵。"""

    name: str
    source: Path  # 原始文件或工程清单路径
    rate: int  # 原始采样率，仅用于界面显示
    channels: int
    lanes: tuple[Lane, ...]  # 第一条固定是母带
    project: Path | None = None


def spectrogram(samples: np.ndarray, rate: int) -> np.ndarray:
    """用 Hann 窗 FFT 幅度做最大值池化，生成尺寸受限的对数频率总览图喵。

    返回 uint8 的二维数组，值域 0~255，形状约为 (频带数, 时间列数)，高频行在前。
    """
    # FFT 窗长约 32 ms，且取 2 的幂、下限 256
    fft_size = max(256, 2 ** round(np.log2(rate * 0.032)))
    hop = fft_size // 2
    windows = (len(samples) + hop - 1) // hop
    # 总览图宽度封顶 2048 列，再长也没有像素可画
    width = min(2048, windows)
    # 频带按几何级数切分（约 80 段），再做最大值池化，任何缩放下短促的声音都不会消失
    bands = np.unique(np.geomspace(1, fft_size // 2 + 1, 81).astype(int)) - 1
    overview = np.zeros((width, len(bands)), dtype=np.float32)
    window = np.hanning(fft_size).astype(np.float32)
    # 每次处理 256 帧，控制滑动窗口视图占用的内存
    for start in range(0, windows, 256):
        stop = min(start + 256, windows)
        first = start * hop - hop
        last = (stop - 1) * hop + hop
        chunk = samples[max(0, first) : min(last, len(samples))]
        # 首尾不够整帧的部分补零，保证帧数和下标对齐
        chunk = np.pad(chunk, ((max(0, -first), max(0, last - len(samples))), (0, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(chunk, fft_size, axis=0)[
            ::hop
        ]
        # 多声道直接在各帧内取最大幅度，再按频带取最大值
        spectra = np.abs(rfft(frames * window, axis=-1)).max(axis=1)
        energy = np.maximum.reduceat(spectra, bands, axis=1)
        bins = np.arange(start, stop) * width // windows
        np.maximum.at(overview, bins, energy)
    # 归一化到 dBFS，再映射到 0~255；2 / window.sum() 是 Hann 窗的幅度补偿
    db = 20 * np.log10(np.maximum(overview * (2 / window.sum()), 1e-8))
    return np.ascontiguousarray(
        np.clip((db.T[::-1] + 80) / 80, 0, 1) * 255, dtype=np.uint8
    )


# 轨道类型到界面默认显示名的映射
_NAMES = {
    TrackKind.MASTER: "输入音频",
    TrackKind.BACKGROUND: "背景",
    TrackKind.MUSIC: "伴奏",
    TrackKind.MUSIC_VOCALS: "歌声",
    TrackKind.ANIMAL: "动物声",
    TrackKind.ENVIRONMENT: "环境音",
}


def load_session(path: Path, monitor_rate: int) -> Session:
    """从音频文件或工程目录/`timeline.json` 构建试听 `Session`，全部轨重采样到 `monitor_rate` 喵。

    工程模式下会校验 `schema_version`、轨道文件必须位于工程目录内、且恰好有一条母带；
    非母带轨的采样率和帧数必须和母带完全一致，否则抛 `ValueError`。
    """
    # 传目录时默认找里面的 timeline.json
    if path.is_dir():
        path = path / "timeline.json"
    project = None
    name = path.name
    # 默认只有一条“输入音频”轨；下面识别到工程时会被整体替换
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
            # 解析后的真实路径必须在工程目录内，挡住 ../ 之类越界引用
            if not file.is_relative_to(project):
                raise ValueError("轨道文件位于工程目录之外")
            label = str(track.get("display_name") or _NAMES.get(kind) or track["label"])
            # 工程里说话人默认叫 "Speaker N"，界面统一换成中文前缀
            if kind == TrackKind.SPEECH and label.startswith("Speaker "):
                label = label.replace("Speaker ", "说话人 ", 1)
            files.append((label, kind, file))
        if sum(kind == TrackKind.MASTER for _, kind, _ in files) != 1:
            raise ValueError("工程需要一条输入母带")
        # 母带固定排第一条，后面各轨的相对顺序保持不变
        files.sort(key=lambda item: item[1] != TrackKind.MASTER)

    lanes: list[Lane] = []
    native_rate = channels = frames = 0
    for label, kind, file in files:
        audio = load_master_audio(file)
        if not audio.frame_count:
            raise ValueError(f"空音轨：{file.name}")
        if not lanes:
            # 第一条（母带）定下原始采样率、声道数和帧数，也用于界面显示
            native_rate, channels, frames = (
                audio.sample_rate,
                audio.channels,
                audio.frame_count,
            )
        elif (audio.sample_rate, audio.frame_count) != (native_rate, frames):
            # 其余轨道必须和母带逐样本对齐，否则时间轴对不上
            raise ValueError(f"音轨与母带未对齐：{file.name}")
        samples = audio.samples
        # 超过双声道就折叠成单声道，监视器最多只播两声道
        if audio.channels > 2:
            samples = samples.mean(axis=1, keepdims=True)
        samples = _resample(samples, audio.sample_rate, monitor_rate)
        lanes.append(Lane(label, kind, samples, spectrogram(samples, monitor_rate)))
    return Session(name, path, native_rate, channels, tuple(lanes), project)
