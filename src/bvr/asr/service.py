"""单声道、采样点对齐语音窗口的可复用 CPU 识别器喵。SenseVoice + Silero VAD。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import sherpa_onnx

from ..audio import AudioInput, load_audio
from ..config import EngineConfig
from ..errors import ModelError
from ..models import ensure_asr_models
from ..models.manifest import (
    AUDIO_TAGGER_LABELS,
    AUDIO_TAGGER_MODEL,
    SENSE_VOICE_MODEL,
    SENSE_VOICE_TOKENS,
    SILERO_VAD_MODEL,
)
from ..progress import ProgressCallback, ProgressStage, ProgressTracker
from ..semantic import SemanticAssessor
from ..soundscape import SoundscapeAnalyzer
from ..timeline import TimedToken, TimelineClip, Utterance
from ..vad import SileroSegmenter
from .activity import SemanticActivityGate, SemanticCutPolicy
from .project import write_project_transcript
from .stream import TranscriptionStream

# 支持的语种取值，`auto` 交给模型自己判断。
LANGUAGES = ("auto", "zh", "en", "yue", "ja", "ko")
# 识别器统一工作的采样率。
RATE = 16000
# 流式转写默认的 VAD 端点参数。离线转写用的 350 ms 静音和 30 秒单段上限
# 会让持续背景声或连续说话一直占在同一段里，迟迟不产出定稿字幕喵。
STREAM_VAD_THRESHOLD = 0.5
STREAM_MIN_SILENCE_MS = 200
STREAM_MAX_SPEECH_SECONDS = 8.0

# 转写任务的总体进度权重：模型加载通常很快，解码占绝大部分时间喵。
ASR_STAGES = (
    ProgressStage("prepare", "正在加载语音识别模型", 0.08),
    ProgressStage("decode", "正在转写字幕", 0.92),
)


def _normalize_pcm(pcm: np.ndarray) -> np.ndarray:
    """把整数型 PCM 归一化成 float32；浮点输入原样返回。

    有符号整数按满量程缩放，无符号整数再整体平移 -1.0 到 [-1, 1] 区间。
    """
    if not np.issubdtype(pcm.dtype, np.integer):
        return pcm
    scale = float(2 ** (np.iinfo(pcm.dtype).bits - 1))
    normalized = pcm.astype(np.float32) / scale
    # 无符号整数的零点在中间，不减 1.0 会整体偏直流。
    if np.issubdtype(pcm.dtype, np.unsignedinteger):
        normalized -= 1.0
    return normalized


def _windows(
    samples: np.ndarray, regions: Iterable[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """合并相邻语音区间并加前后留白，再按上限切成若干推理窗口返回。

    间隔不超过 300 ms 的区间会合并以保留词间停顿；每个窗口最长 30 秒，超长时在静音处切开喵。
    """
    merged: list[tuple[int, int]] = []
    for start, end in sorted(regions):
        start, end = max(0, start), min(len(samples), end)
        if end <= start:
            continue
        # 300 ms 以内的空隙当作词间停顿，合并进同一个窗口。
        if merged and start - merged[-1][1] <= RATE * 300 // 1000:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    # 前后各留 100 ms 余量，免得切掉首尾弱音。
    padding = RATE // 10
    for start, end in merged:
        start, end = max(0, start - padding), min(len(samples), end + padding)
        while end - start > 30 * RATE:
            # 在最后五秒里找能量最低的 20 ms 帧下刀，切点落在该帧中间。
            tail = start + 25 * RATE
            frames = samples[tail : start + 30 * RATE].reshape(-1, RATE // 50)
            power = np.mean(np.square(frames), axis=1)
            cut = tail + int(np.argmin(power)) * (RATE // 50) + RATE // 100
            yield start, cut
            start = cut
        yield start, end


class Transcriber:
    """只加载一次 SenseVoiceSmall 和 Silero；所有对外时间都是毫秒喵。"""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        auto_download: bool = True,
        language: str = "auto",
        num_threads: int = 4,
        use_itn: bool = True,
        stream_semantic: bool = True,
        stream_semantic_policy: SemanticCutPolicy | None = None,
        progress: ProgressCallback | None = None,
    ) -> None:
        """校验语种、准备模型文件并初始化 VAD 与离线识别器。

        ``use_itn`` 控制 SenseVoice 的逆文本正则化与标点输出，默认开启喵。
        ``stream_semantic`` 开启后，流式转写会用 AudioSet 音效标签器识别
        高置信度的纯背景和纯音乐窗口，提前收口持续占用的 VAD 段；模型缺失时
        自动退回 VAD 加单段上限的行为。``stream_semantic_policy`` 可调整窗口、
        阈值和最短确认时长。
        """
        if language not in LANGUAGES:
            raise ValueError(f"不支持的 ASR 语种：{language}")
        self._tracker = (
            ProgressTracker(progress, ASR_STAGES) if progress is not None else None
        )
        if self._tracker is not None:
            self._tracker.start("prepare", detail="正在检查模型文件")
            self._tracker.update("prepare", None, detail="正在检查或下载模型")
        # 单次推理上限 30 秒，和 `_windows` 的切分阈值保持一致。
        config = EngineConfig(num_threads=num_threads, max_speech_seconds=30)
        # 自动下载模式下把流式语义门控模型一并备齐；离线模式只校验 ASR 核心资产，
        # 标签模型存在就启用，不存在则继续使用 VAD 兜底，避免旧缓存无法启动。
        root = ensure_asr_models(
            models_dir,
            download=auto_download,
            include_semantic=auto_download and stream_semantic,
        )
        if self._tracker is not None:
            self._tracker.update(
                "prepare", 0.5, detail="模型文件已就绪，正在加载识别器"
            )
        self.language = language
        self.use_itn = use_itn
        self.stream_semantic = stream_semantic
        self.stream_semantic_policy = stream_semantic_policy or SemanticCutPolicy()
        self._models_root = root
        self._num_threads = num_threads
        self._stream_semantic: SemanticAssessor | None = None
        self._stream_semantic_loaded = False
        self._semantic_lock = Lock()
        self._vad = SileroSegmenter(root / SILERO_VAD_MODEL.filename, config)
        # 流式转写单独用更短的端点窗口；每次 open_stream 可以按需覆盖。
        self._stream_vad_config = EngineConfig(
            num_threads=num_threads,
            vad_threshold=STREAM_VAD_THRESHOLD,
            min_silence_ms=STREAM_MIN_SILENCE_MS,
            max_speech_seconds=STREAM_MAX_SPEECH_SECONDS,
        )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(root / SENSE_VOICE_MODEL.filename),
            tokens=str(root / SENSE_VOICE_TOKENS.filename),
            num_threads=num_threads,
            provider="cpu",
            language=language,
            use_itn=use_itn,
        )
        # sherpa-onnx 的识别器不是线程安全的，所有解码都要排队过这把锁。
        self._lock = Lock()
        if self._tracker is not None:
            self._tracker.finish("prepare", detail="模型已就绪")

    @property
    def progress_tracker(self) -> ProgressTracker | None:
        """返回本实例的进度跟踪器；未传入进度回调时为 ``None``喵。"""
        return self._tracker

    def transcribe(
        self,
        source: AudioInput,
        *,
        track_id: str = "speech",
        speaker_id: str | None = None,
        offset_ms: int = 0,
        clips: Iterable[TimelineClip] | None = None,
        progress: Callable[[float | None, str], None] | None = None,
    ) -> tuple[Utterance, ...]:
        """转写单条音轨，返回 `Utterance` 元组；clips 是轨内局部时间，offset_ms 是它在主时间轴上的起点。

        输入可以是文件、编码后的字节或 `(PCM, rate)`。浮点 PCM 归一到 [-1, 1]，有符号/无符号整数按满量程处理。
        没给 clips 时由 Silero 检测语音区间。
        """
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")
        if (
            isinstance(source, tuple)
            and len(source) == 2
            and isinstance(source[0], np.ndarray)
        ):
            source = (_normalize_pcm(source[0]), source[1])
        audio = load_audio(source, target_rate=RATE)
        if clips is None:
            if progress is not None:
                progress(None, "正在检测语音区间")
            regions = [
                (s.start_sample, s.end_sample)
                for s in self._vad.segments(audio.samples)
            ]
        else:
            # clip 是毫秒，16 kHz 下 1 ms 正好 16 个采样点。
            regions = [(c.start_ms * 16, c.end_ms * 16) for c in clips]
        utterances = []
        # 最后一个重采样帧可能略微超出主时间轴，用源时长来兜底。
        duration = audio.source_duration_seconds
        recording_end_ms = offset_ms + round(
            1000 * (audio.duration_seconds if duration is None else duration)
        )
        windows = list(_windows(audio.samples, regions))
        if progress is not None:
            progress(0.0, f"共 {len(windows)} 段语音")
        for index, (start, end) in enumerate(windows, 1):
            caption = self._decode(
                audio.samples[start:end],
                start,
                offset_ms,
                track_id,
                speaker_id,
                recording_end_ms=recording_end_ms,
            )
            if caption is not None:
                utterances.append(caption)
            if progress is not None:
                progress(index / max(1, len(windows)), f"第 {index}/{len(windows)} 段")
        return tuple(utterances)

    def _decode(
        self,
        samples: np.ndarray,
        start_sample: int,
        offset_ms: int,
        track_id: str,
        speaker_id: str | None,
        *,
        recording_end_ms: int | None = None,
    ) -> Utterance | None:
        """解码单个窗口的 PCM，返回带时间戳的 `Utterance`；静音或空文本返回 `None`。"""
        # 不足 40 ms 或者整段全零的窗口没必要送进模型。
        if len(samples) < RATE // 40 or not np.any(samples):
            return None
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(RATE, samples)
            self._recognizer.decode_stream(stream)
            result = stream.result
        text = result.text.strip()
        if not text:
            return None
        start_ms = offset_ms + round(start_sample * 1000 / RATE)
        end_ms = offset_ms + round((start_sample + len(samples)) * 1000 / RATE)
        # 窗口可能被重采样尾巴撑出主时间轴，这里夹回录音结束点。
        if recording_end_ms is not None:
            end_ms = min(end_ms, recording_end_ms)
        if len(result.tokens) != len(result.timestamps):
            raise ModelError("SenseVoice 返回的 token 与时间戳数量不一致")
        tokens = []
        for token, t in zip(result.tokens, result.timestamps, strict=True):
            # 模型给的是相对时间（秒），换算成全局毫秒后夹在句子的起止范围内。
            time_ms = offset_ms + round(1000 * (start_sample / RATE + t))
            tokens.append(TimedToken(token, min(end_ms, max(start_ms, time_ms))))
        # 语种标记形如 `<|zh|>`，去掉两侧装饰符；空串视为未知语种。
        language = result.lang.removeprefix("<|").removesuffix("|>") or None
        return Utterance(
            track_id, speaker_id, start_ms, end_ms, text, language, tuple(tokens)
        )

    def open_stream(
        self,
        *,
        track_id: str = "speech",
        speaker_id: str | None = None,
        offset_ms: int = 0,
        vad_threshold: float | None = None,
        min_silence_ms: int | None = None,
        max_speech_seconds: float | None = None,
        semantic_policy: SemanticCutPolicy | None = None,
    ) -> TranscriptionStream:
        """开启一条 16 kHz 单声道 PCM 流式转写；端点检测结束后才输出定稿的语音。

        默认用比离线转写更短的流式端点参数：静音 200 ms 收句、单段最长 8 秒，
        即使麦克风持续有背景声也会在单段上限内强制收口并产出字幕。默认还会用
        AudioSet 标签器确认纯背景或纯音乐窗口，连续命中且当前段达到最短确认时长
        后在首个安全窗结束处提前收口，切点之后的音频重新交给 VAD 判定；说话、
        歌声和模糊窗口继续由 VAD 与上限处理。需要适配具体环境时可以用
        ``vad_threshold``、``min_silence_ms``、``max_speech_seconds`` 和
        ``semantic_policy`` 覆盖喵。
        """
        if not isinstance(offset_ms, int) or offset_ms < 0:
            raise ValueError("offset_ms 必须是非负整数")
        config = self._stream_vad_config
        if (
            vad_threshold is not None
            or min_silence_ms is not None
            or max_speech_seconds is not None
        ):
            config = replace(
                config,
                vad_threshold=(
                    config.vad_threshold if vad_threshold is None else vad_threshold
                ),
                min_silence_ms=(
                    config.min_silence_ms if min_silence_ms is None else min_silence_ms
                ),
                max_speech_seconds=(
                    config.max_speech_seconds
                    if max_speech_seconds is None
                    else max_speech_seconds
                ),
            )

        def decode(samples: np.ndarray, start: int) -> Utterance | None:
            """把流里切出来的一段音频交给本实例解码，固定绑定当前 track 和 offset。"""
            return self._decode(samples, start, offset_ms, track_id, speaker_id)

        semantic_gate = None
        assessor = self._get_stream_semantic()
        if assessor is not None:
            policy = semantic_policy or self.stream_semantic_policy
            analyzer = SoundscapeAnalyzer(
                assessor,
                window_seconds=policy.window_seconds,
                # 门控每次只评一个完整窗，hop 交给 SemanticActivityGate 控制。
                hop_seconds=policy.window_seconds,
                confidence_threshold=0.0,
            )
            semantic_gate = SemanticActivityGate(analyzer, policy)

        return TranscriptionStream(
            self._vad.new_detector(config),
            decode,
            max_speech_seconds=config.max_speech_seconds,
            offset_ms=offset_ms,
            semantic_gate=semantic_gate,
        )

    def _get_stream_semantic(self) -> SemanticAssessor | None:
        """按需加载流式语义门控模型；离线且模型缺失时返回 ``None``喵。"""
        if not self.stream_semantic:
            return None
        if self._stream_semantic_loaded:
            return self._stream_semantic
        with self._semantic_lock:
            if not self._stream_semantic_loaded:
                model = self._models_root / AUDIO_TAGGER_MODEL.filename
                labels = self._models_root / AUDIO_TAGGER_LABELS.filename
                if model.is_file() and labels.is_file():
                    self._stream_semantic = SemanticAssessor(
                        model,
                        labels,
                        EngineConfig(
                            num_threads=self._num_threads,
                            max_speech_seconds=30,
                        ),
                    )
                self._stream_semantic_loaded = True
        return self._stream_semantic

    def transcribe_project(self, project: Path | str) -> dict[str, Any]:
        """返回补全转写后的时间轴，并在工程源文件旁写出 `timeline.asr.json`。"""
        return write_project_transcript(self, Path(project).expanduser())
