"""加载对齐好的试听缓冲区，并计算它们的时频总览图喵。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.fft import rfft

from .._paths import AudioFile, audio_file, existing_path, io_path, raw_path
from ..asr.project_io import Version, read_json, version
from ..audio import _resample, load_master_audio
from ..errors import BvrError
from ..timeline import TimedToken, TrackKind, Utterance
from .commands import requested_input


@dataclass(frozen=True)
class Lane:
    """界面里的一条音轨：显示名、轨道类型、监听采样率下的波形和频谱图喵。"""

    name: str
    kind: TrackKind
    samples: np.ndarray  # 形状 (frames, channels)，已重采样到监听采样率
    spectrum: np.ndarray  # 纵轴高频在上，横轴时间从左到右的频谱总览
    utterances: tuple[Utterance, ...] = ()  # 这条轨上的字幕，按开始时间排序
    in_remix: bool | None = None  # None = v1 旧工程：按轨道种类推断
    inverted_stereo: bool = False  # 在重采样及片段播放前按全轨验证


@dataclass(frozen=True)
class Session:
    """一次打开的试听会话：原始文件或工程的信息加上全部 lane，母带排在第一条喵。"""

    name: str
    source: Path  # 原始文件或工程清单路径
    rate: int  # 原始采样率，仅用于界面显示
    channels: int
    lanes: tuple[Lane, ...]  # 第一条固定是母带
    project: Path | None = None
    _directory: os.stat_result | None = field(default=None, repr=False)
    _manifest: Version | None = field(default=None, repr=False)
    _audio: tuple[AudioFile, ...] = field(default=(), repr=False)

    @property
    def can_rerun(self) -> bool:
        """重转命令接收工程目录，因此只允许对实际打开的标准清单发起。"""
        return (
            self.project is not None
            and self.source.name == "timeline.json"
            and any(lane.kind is TrackKind.SPEECH for lane in self.lanes)
        )

    @property
    def input_audio(self) -> Path:
        """子进程使用试听时定位的实际文件，启动期间链接改指也不会读到别的录音。"""
        if self.project is not None or len(self._audio) != 1:
            raise BvrError("请先打开一份录音")
        return self._audio[0].physical

    def check(self, *, previous: Session | None = None) -> None:
        """重跑和回读前重新核对原始别名、工程及载入的音频，允许字幕另行更新。"""
        if previous is not None and (
            self.project != previous.project
            or self.source != previous.source
            or self._manifest != previous._manifest
            or self._audio != previous._audio
            or self._directory is None
            or previous._directory is None
            or not os.path.samestat(self._directory, previous._directory)
        ):
            raise BvrError("重载时工程或原始音轨已更改，请重新打开")
        if self.project is not None:
            directory, info = existing_path(self.source.parent)
            if (
                directory != self.project
                or self._directory is None
                or not os.path.samestat(info, self._directory)
                or version(directory / self.source.name) != self._manifest
            ):
                raise BvrError("工程或清单已更改，请重新打开")
        if not self._audio or any(audio_file(a.requested) != a for a in self._audio):
            raise BvrError("音频文件已更改，请重新打开")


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


def _utterances(raw: object) -> tuple[Utterance, ...]:
    """把工程里 `utterances` 的原始 JSON 解析成按开始时间排序的字幕元组喵。

    缺字段或时间非法的条目直接跳过，避免一条坏字幕挡住整条音轨的试听。
    """
    if not isinstance(raw, list):
        return ()
    result: list[Utterance] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        start, end = item.get("start_ms"), item.get("end_ms")
        text = item.get("text")
        if (
            type(start) is not int
            or type(end) is not int
            or not isinstance(text, str)
            or start < 0
            or end <= start
        ):
            continue
        tokens: list[TimedToken] = []
        raw_tokens = item.get("tokens")
        if isinstance(raw_tokens, list):
            for token in raw_tokens:
                if not isinstance(token, dict):
                    continue
                token_text, time_ms = token.get("text"), token.get("time_ms")
                if isinstance(token_text, str) and type(time_ms) is int:
                    tokens.append(TimedToken(token_text, time_ms))
        track_id = item.get("track_id")
        speaker_id = item.get("speaker_id")
        language = item.get("language")
        result.append(
            Utterance(
                track_id=track_id if isinstance(track_id, str) else "",
                speaker_id=speaker_id if isinstance(speaker_id, str) else None,
                start_ms=start,
                end_ms=end,
                text=text,
                language=language if isinstance(language, str) else None,
                tokens=tuple(tokens),
            )
        )
    result.sort(key=lambda utterance: (utterance.start_ms, utterance.end_ms))
    return tuple(result)


def _sidecar_utterances(path: Path) -> dict[str, object]:
    """读取 `timeline.json` 同目录的 `timeline.asr.json`，返回 track_id 到字幕列表的映射喵。

    只用于给界面补字幕；文件不存在或格式不对时返回空字典，不影响试听。
    """
    if path.name != "timeline.json":
        return {}
    sidecar = path.with_name("timeline.asr.json")
    try:
        if version(sidecar, output=True) is None:
            return {}
        data = read_json(sidecar)
    except (OSError, ValueError, BvrError):
        return {}
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != "bvr.timeline.v1"
        or not isinstance(data.get("tracks"), list)
    ):
        return {}
    result: dict[str, object] = {}
    for track in data["tracks"]:
        if not isinstance(track, dict):
            continue
        track_id = track.get("track_id")
        if isinstance(track_id, str) and isinstance(track.get("utterances"), list):
            result[track_id] = track["utterances"]
    return result


def load_session(path: Path | str, monitor_rate: int) -> Session:
    """从音频文件或工程目录/`timeline.json` 构建试听 `Session`，全部轨重采样到 `monitor_rate` 喵。

    工程模式下会校验 `schema_version`、轨道文件必须位于工程目录内、且恰好有一条母带；
    非母带轨的采样率和帧数必须和母带完全一致，否则抛 `ValueError`。
    """
    # 传目录时默认找里面的 timeline.json
    path = requested_input(path)
    if io_path(path).is_dir():
        path = path / "timeline.json"
    project = None
    directory = None
    manifest_version = None
    recordings: list[AudioFile] = []
    left_reference = False
    name = path.name
    # 默认只有一条“输入音频”轨；下面识别到工程时会被整体替换
    files: list[tuple[str, TrackKind, Path, object]] = []
    membership: dict[Path, bool] = {}
    if path.suffix.lower() != ".json":
        recording = audio_file(path)
        recordings.append(recording)
        files.append(("输入音频", TrackKind.MASTER, recording.physical, None))
    else:
        project, directory = existing_path(path.parent)
        actual = project / path.name
        manifest_version = version(actual)
        if manifest_version is None:
            raise BvrError("未找到工程清单")
        manifest = read_json(actual)
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != "bvr.timeline.v1"
        ):
            raise ValueError("请选择 BVR 的 timeline.json")
        name = str(manifest.get("source_name") or project.name)
        metadata = manifest.get("metadata")
        left_reference = (
            isinstance(metadata, dict)
            and metadata.get("analysis_downmix") == "mono_master_left"
        )
        remix_ids = (
            metadata.get("remix_track_ids") if isinstance(metadata, dict) else None
        )
        if remix_ids is not None and not (
            isinstance(remix_ids, list) and all(isinstance(x, str) for x in remix_ids)
        ):
            raise ValueError("工程的 remix_track_ids 必须是轨道 ID 列表")
        sidecar = _sidecar_utterances(actual)
        for track in manifest["tracks"]:
            if not isinstance(track, dict):
                raise TypeError("工程轨道信息无效")
            kind = TrackKind(track["kind"])
            name_on_disk = track.get("file")
            if not isinstance(name_on_disk, str) or os.path.basename(name_on_disk) in (
                "",
                ".",
                "..",
            ):
                raise ValueError("需要工程轨道文件名")
            recording = audio_file(project / raw_path(name_on_disk))
            recordings.append(recording)
            file = recording.physical
            # 解析后的真实路径必须在工程目录内，挡住 ../ 之类越界引用
            if not file.is_relative_to(project):
                raise ValueError("轨道文件位于工程目录之外")
            label = str(track.get("display_name") or _NAMES.get(kind) or track["label"])
            # 工程里说话人默认叫 "Speaker N"，界面统一换成中文前缀
            if kind == TrackKind.SPEECH and label.startswith("Speaker "):
                label = label.replace("Speaker ", "说话人 ", 1)
            raw_utterances = track.get("utterances")
            if not isinstance(raw_utterances, list):
                track_id = track.get("track_id")
                raw_utterances = (
                    sidecar.get(track_id) if isinstance(track_id, str) else None
                )
            if remix_ids is not None:
                membership[file] = track.get("track_id") in remix_ids
            files.append((label, kind, file, raw_utterances))
        if sum(kind == TrackKind.MASTER for _, kind, _, _ in files) != 1:
            raise ValueError("工程需要一条输入母带")
        # 母带固定排第一条，后面各轨的相对顺序保持不变
        files.sort(key=lambda item: item[1] != TrackKind.MASTER)

    lanes: list[Lane] = []
    native_rate = channels = frames = 0
    for label, kind, file, raw_utterances in files:
        audio = load_master_audio(
            file, clip=kind != TrackKind.BACKGROUND and not membership.get(file, False)
        )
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
        lanes.append(
            Lane(
                label,
                kind,
                samples,
                spectrogram(samples, monitor_rate),
                _utterances(raw_utterances),
                membership.get(file),
                # 旧工程和常规输入不能因写母带时的量化碰巧消掉差异而改变参考。
                audio.inverted_stereo
                and (project is None or (kind == TrackKind.MASTER and left_reference)),
            )
        )
    session = Session(
        name,
        path,
        native_rate,
        channels,
        tuple(lanes),
        project,
        directory,
        manifest_version,
        tuple(recordings),
    )
    session.check()
    return session
