"""单声道、采样点对齐语音窗口的可复用 CPU 识别器喵。SenseVoice + Silero VAD。"""

from __future__ import annotations

import logging
import operator
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Lock, local
from typing import Any, SupportsIndex
from unicodedata import category

import numpy as np
import sherpa_onnx

from .._audio_clock import finite_real, integer, offset_millis
from .._options import boolean
from .._pitch import has_varying_pitch
from ..audio import AudioInput, load_audio
from ..config import EngineConfig
from ..errors import ModelError, ModelUnavailableError
from ..models import ensure_asr_models
from ..models.manifest import (
    SENSE_VOICE_MODEL,
    SENSE_VOICE_TOKENS,
    SILERO_VAD_MODEL,
)
from ..models.storage import resolve_models_dir
from ..models.sync import stream_semantic_files, verify_stream_vad
from ..progress import ProgressCallback, ProgressStage, ProgressTracker
from ..semantic import SemanticAssessor
from ..soundscape import SoundscapeAnalyzer
from ..timeline import TimedToken, TimelineClip, Utterance
from ..vad import SileroSegmenter
from ._stream_gain import LevelDetector, stream_vad_gain
from .activity import SemanticActivityGate, SemanticCutPolicy
from .clip_audio import clip_windows, padded_regions, split_long_region
from .echo import reduce_window_echo
from .project import write_project_transcript
from .stream import TranscriptionStream

# 支持的语种取值，`auto` 交给模型自己判断。
LANGUAGES = ("auto", "zh", "en", "yue", "ja", "ko")
# ITN 有时只给出句读。仅过滤明确的停顿和句末标记，保留 #、%、@ 等可朗读符号。
_SENTENCE_PUNCTUATION = frozenset(".,!?;:。．，、！？；：…｡､")
# 识别器统一工作的采样率。
RATE = 16000
# 只给离线弱录音的端点检测提升电平，峰值目标 -18 dBFS，最多提升 30 dB。
_VAD_TARGET_PEAK = 10 ** (-18 / 20)
_VAD_MAX_GAIN = 10 ** (30 / 20)
_VAD_NOISE_PEAK = 4 / 32768
# 流式转写默认的 VAD 端点参数。离线转写用的 350 ms 静音和 30 秒单段上限
# 会让持续背景声或连续说话一直占在同一段里，迟迟不产出定稿字幕喵。
STREAM_VAD_THRESHOLD = 0.5
STREAM_MIN_SILENCE_MS = 200
STREAM_MAX_SPEECH_SECONDS = 8.0
# 仅对实测有效的流式硬切窗口给 SenseVoice 补 100 ms 尾静音。
_HARD_CUT_PADDING = RATE // 10

# 转写任务的总体进度权重：模型加载通常很快，解码占绝大部分时间喵。
ASR_STAGES = (
    ProgressStage("prepare", "正在加载语音识别模型", 0.08),
    ProgressStage("decode", "正在转写字幕", 0.92),
)


def _only_punctuation(text: str) -> bool:
    """只含句读、空白或格式控制符；保留数字、单位和能独立表达含义的符号。"""
    return all(
        char in _SENTENCE_PUNCTUATION or char.isspace() or category(char) == "Cf"
        for char in text
    )


def _clip_sample(ms: int) -> int:
    # NumPy 整数直接乘采样率会按原位宽溢出。先取 Python 整数，不截断小数。
    if isinstance(ms, (bool, np.bool_)):
        raise TypeError("clips 的时间必须是整数毫秒")
    return operator.index(ms) * (RATE // 1000)


def _clip_regions(clips: Iterable[TimelineClip]) -> Iterator[tuple[int, int]]:
    # 延迟到 clip_windows 固定录音路径之后再进入调用方提供的迭代器。
    for clip in clips:
        yield _clip_sample(clip.start_ms), _clip_sample(clip.end_ms)


def _quiet_vad_levels(samples: np.ndarray) -> tuple[float, float] | None:
    """只为整体偏轻的录音计算一组固定偏置和增益。避免静音占比影响语音电平。"""
    low, high = float(np.min(samples)), float(np.max(samples))
    # 两个极值相距足够远时，移除任何直流偏置后峰值都不低。
    if not _VAD_NOISE_PEAK < high - low < 2 * _VAD_TARGET_PEAK:
        return None
    mean = float(np.mean(samples, dtype=np.float64))
    # 微小均值也可能来自发音本身。避免把量化后的数字静音变成恒定底噪。
    if abs(mean) < 0.01 * max(high - mean, mean - low):
        mean = 0.0
    peak = max(high - mean, mean - low)
    if not _VAD_NOISE_PEAK < peak < _VAD_TARGET_PEAK:
        return None
    # 仅在峰值附近一秒内检查码值和周期，不对整段长录音排序或复制。
    # argmax 在只读数组上可能复制所有样本。按秒寻找第一个峰值。
    extreme = high if high - mean >= mean - low else low
    for start in range(0, len(samples), RATE):
        matches = samples[start : start + RATE] == extreme
        if matches.any():
            center = start + int(matches.argmax())
            local = samples[max(0, center - RATE // 2) : center + RATE // 2]
            if np.unique(local).size < 8 or not has_varying_pitch(local, peak, RATE):
                return None
            break
    # 在 4 到 8 个 int16 码值的峰值范围内逐渐放开增益，保留噪底附近的原检测。
    ramp = min(1.0, peak / _VAD_NOISE_PEAK - 1.0)
    gain = min(_VAD_TARGET_PEAK / peak, 1.0 + ramp * (_VAD_MAX_GAIN - 1.0))
    return mean, gain


def _detected_regions(
    vad: SileroSegmenter, samples: np.ndarray, *, quiet_vad: bool
) -> list[tuple[int, int]]:
    levels = _quiet_vad_levels(samples) if quiet_vad else None
    if levels is None:
        detected = vad.segments(samples)
    else:
        mean, gain = levels
        detected = vad.segments(samples, input_mean=mean, input_gain=gain)
    return [(s.start_sample, s.end_sample) for s in detected]


def _regular_pulses(samples: np.ndarray) -> bool:
    """仅识别完整的双电平数字脉冲列。输入是未经补零或回声处理的 16 kHz 窗口。"""
    # 至少四个完整脉冲，每两个脉冲之间至少有 20 ms 的恒定底线。
    gap = RATE // 50
    if len(samples) < 3 * gap or samples[0] != samples[-1]:
        return False
    active = samples != samples[0]
    count = np.count_nonzero(active)
    if count < 4 or 50 * count > len(samples):  # 总占空比最多 2%
        return False
    # 不设振幅容差，哪怕一个采样点出现第三个码值也保留整窗。
    indices = np.flatnonzero(active)
    pulse = samples[indices[0]]
    if not isfinite(samples[0]) or not isfinite(pulse):
        return False
    if not np.all(samples[indices] == pulse):
        return False
    steps = np.diff(indices)
    breaks = np.flatnonzero(steps > 1)
    if len(breaks) < 3 or np.any(steps[breaks] <= gap):
        return False
    starts = np.r_[0, breaks + 1]
    widths = np.diff(starts, append=count)
    periods = np.diff(indices[starts])
    # 脉宽最多 2 ms。离散采样后宽度和周期各自的全距至多一点。
    return bool(
        widths.max() <= RATE // 500 and np.ptp(widths) <= 1 and np.ptp(periods) <= 1
    )


def _windows(
    samples: np.ndarray, regions: Iterable[tuple[int, int]]
) -> Iterator[tuple[int, int]]:
    """合并相邻语音区间并加前后留白，再按上限切成若干推理窗口返回。

    间隔不超过 300 ms 的区间会合并以保留词间停顿；每个窗口最长 30 秒，超长时在静音处切开喵。
    """
    for start, end in padded_regions(len(samples), regions):
        yield from split_long_region(samples, start, end)


class Transcriber:
    """只加载一次 SenseVoiceSmall 和 Silero；所有对外时间都是毫秒喵。"""

    _project_progress: local | None = None

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        auto_download: bool = True,
        language: str = "auto",
        num_threads: SupportsIndex = 4,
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
        auto_download = boolean(auto_download, "auto_download")
        use_itn = boolean(use_itn, "use_itn")
        stream_semantic = boolean(stream_semantic, "stream_semantic")
        if language not in LANGUAGES:
            raise ValueError(f"不支持的 ASR 语种：{language}")
        num_threads = integer(num_threads, "num_threads")
        if not 1 <= num_threads <= np.iinfo(np.int32).max:
            raise ValueError("num_threads 必须是 int32 范围内的正整数")
        if stream_semantic_policy is not None and not isinstance(
            stream_semantic_policy, SemanticCutPolicy
        ):
            raise TypeError("stream_semantic_policy 必须是 SemanticCutPolicy")
        if stream_semantic and stream_semantic_policy is not None:
            stream_semantic_policy._check_tagger_window()
        root = resolve_models_dir(models_dir)
        self._tracker = (
            ProgressTracker(progress, ASR_STAGES) if progress is not None else None
        )
        self._project_progress = local()
        if self._tracker is not None:
            self._tracker.start("prepare", detail="正在检查模型文件")
            self._tracker.update("prepare", None, detail="正在检查或下载模型")
        # 单次推理上限 30 秒，和 `_windows` 的切分阈值保持一致。
        config = EngineConfig(num_threads=num_threads, max_speech_seconds=30)
        # 自动下载模式下把流式语义门控模型一并备齐；离线模式只校验 ASR 核心资产，
        # 标签模型存在就启用，不存在则继续使用 VAD 兜底，避免旧缓存无法启动。
        root = ensure_asr_models(
            root,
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
        """工程转写期间返回当前线程的任务进度，其他时候返回初始化跟踪器。"""
        return getattr(self._project_progress, "tracker", None) or self._tracker

    def transcribe(
        self,
        source: AudioInput,
        *,
        track_id: str = "speech",
        speaker_id: str | None = None,
        offset_ms: SupportsIndex = 0,
        clips: Iterable[TimelineClip] | None = None,
        quiet_vad: bool = False,
        reduce_echo: bool = False,
        progress: Callable[[float | None, str], None] | None = None,
    ) -> tuple[Utterance, ...]:
        """转写单条音轨，返回 `Utterance` 元组；clips 是轨内局部时间，offset_ms 是它在主时间轴上的起点。

        输入可以是文件、编码后的字节或 `(PCM, rate)`。浮点 PCM 归一到 [-1, 1]，有符号/无符号整数按满量程处理。
        显式指定 clips 时仅识别选区并集，选区外的留白与合窗间隙按原时长补静音。
        没给 clips 时由 Silero 检测语音区间。若已确认整段低电平录音含有人声，
        可用 quiet_vad=True 仅提高本次检测的输入电平。变速机械声仍可能误触发。
        录音含固定延时回声时可用 reduce_echo=True，仅处理送入识别器的窗口。
        两个选项都不支持选区，默认关闭。
        """
        quiet_vad = boolean(quiet_vad, "quiet_vad")
        reduce_echo = boolean(reduce_echo, "reduce_echo")
        if reduce_echo and clips is not None:
            raise ValueError("reduce_echo 只适用于单录音，不能同时指定 clips")
        if quiet_vad and clips is not None:
            raise ValueError("指定 clips 后不运行语音检测，不能同时启用 quiet_vad")
        offset_ms = offset_millis(offset_ms)
        if clips is not None:
            blocks, duration = clip_windows(source, _clip_regions(clips))
        else:
            audio = load_audio(source, target_rate=RATE)
            if progress is not None:
                progress(None, "正在检测语音区间")
            regions = _detected_regions(self._vad, audio.samples, quiet_vad=quiet_vad)
            blocks = [
                (start, audio.samples[start:end])
                for start, end in _windows(audio.samples, regions)
            ]
            duration = (
                audio.duration_seconds
                if audio.source_duration_seconds is None
                else audio.source_duration_seconds
            )
        utterances = []
        recording_end_ms = offset_ms + round(1000 * duration)
        if progress is not None:
            progress(0.0, f"共 {len(blocks)} 段语音")
        for index, (start, samples) in enumerate(blocks, 1):
            # 只处理 VAD 窗口，不能把用户选区外补出的静音当作证据。
            if clips is not None or not _regular_pulses(samples):
                caption = self._decode(
                    reduce_window_echo(samples, RATE) if reduce_echo else samples,
                    start,
                    offset_ms,
                    track_id,
                    speaker_id,
                    recording_end_ms=recording_end_ms,
                )
                if caption is not None:
                    utterances.append(caption)
            if progress is not None:
                progress(index / max(1, len(blocks)), f"第 {index}/{len(blocks)} 段")
        return tuple(utterances)

    def _recognize(self, samples: np.ndarray) -> Any:
        """单次 SenseVoice 推理。在判断尾部 token 前先检查模型时间戳。"""
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(RATE, samples)
            self._recognizer.decode_stream(stream)
            result = stream.result
        if len(result.tokens) != len(result.timestamps):
            raise ModelError("SenseVoice 返回的 token 与时间戳数量不一致")
        if not all(isfinite(t) for t in result.timestamps):
            raise ModelError("SenseVoice 返回的时间戳包含无效值")
        return result

    def _decode(
        self,
        samples: np.ndarray,
        start_sample: int,
        offset_ms: int,
        track_id: str,
        speaker_id: str | None,
        *,
        recording_end_ms: int | None = None,
        pad_end: bool = False,
    ) -> Utterance | None:
        """解码单个窗口的 PCM，返回带时间戳的 `Utterance`；静音或空文本返回 `None`。"""
        # 不足 25 ms 或者整段全零的窗口没必要送进模型。
        if len(samples) < RATE // 40 or not np.any(samples):
            return None
        result = self._recognize(
            np.pad(samples, (0, _HARD_CUT_PADDING)) if pad_end else samples
        )
        # 模型有时把句号落在尾静音里，随字幕终点夹回即可。若有实际内容
        # 落在真实音频之外，改用未填充的输入重试一次，避免额外的词挤在终点。
        if pad_end and any(
            t > len(samples) / RATE and not _only_punctuation(token)
            for token, t in zip(result.tokens, result.timestamps, strict=True)
        ):
            result = self._recognize(samples)
        text = result.text.strip()
        if _only_punctuation(text):
            return None
        start_ms = offset_ms + round(start_sample * 1000 / RATE)
        end_ms = offset_ms + round((start_sample + len(samples)) * 1000 / RATE)
        # 窗口可能被重采样尾巴撑出主时间轴，这里夹回录音结束点。
        if recording_end_ms is not None:
            end_ms = min(end_ms, recording_end_ms)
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
        offset_ms: SupportsIndex = 0,
        vad_threshold: float | None = None,
        min_silence_ms: SupportsIndex | None = None,
        max_speech_seconds: float | None = None,
        semantic_policy: SemanticCutPolicy | None = None,
        recover_onset: bool = True,
        vad_gain: SupportsIndex = 1,
    ) -> TranscriptionStream:
        """开启一条 16 kHz 单声道 PCM 流式转写；端点检测结束后才输出定稿的语音。

        默认用比离线转写更短的流式端点参数：静音 200 ms 收句、单段最长 8 秒，
        即使麦克风持续有背景声也会在单段上限内强制收口并产出字幕。默认还会用
        AudioSet 标签器确认纯背景或纯音乐窗口，连续命中且当前段达到最短确认时长
        后在首个安全窗结束处提前收口，切点之后的音频重新交给 VAD 判定；说话、
        歌声和模糊窗口继续由 VAD 与上限处理。需要适配具体环境时可以用
        ``vad_threshold``、``min_silence_ms``、``max_speech_seconds`` 和
        ``semantic_policy`` 覆盖。静音时长须为正整数毫秒，单段上限为 0.8 至 60 秒。
        自然端点与最终冲刷时，在上限内尝试补回 100 ms 未解码的真实起音。
        设 ``recover_onset=False`` 可保留原 VAD 窗口。逐帧活动始终按 VAD 统计。
        低电平输入可显式将 vad_gain 设为 2、4、8 或 16，仅增强 VAD 的输入。
        默认 1。增益可能使底噪也触发端点，语义判断和识别仍使用原始波形。
        """
        recover_onset = boolean(recover_onset, "recover_onset")
        gain = stream_vad_gain(vad_gain)
        offset_ms = offset_millis(offset_ms)
        policy = (
            self.stream_semantic_policy if semantic_policy is None else semantic_policy
        )
        if not isinstance(policy, SemanticCutPolicy):
            raise TypeError("semantic_policy 必须是 SemanticCutPolicy")
        if self.stream_semantic:
            policy._check_tagger_window()
        config = self._stream_vad_config
        # replace 会调用 EngineConfig 的 Silero 阈值和原生时钟校验。
        if min_silence_ms is not None:
            min_silence_ms = integer(min_silence_ms, "min_silence_ms")
        if max_speech_seconds is not None:
            max_speech_seconds = finite_real(max_speech_seconds, "max_speech_seconds")
            if not config.min_speech_seconds <= max_speech_seconds <= 60:
                raise ValueError("max_speech_seconds 必须在 0.8 到 60 秒之间")
        if (
            vad_threshold is not None
            or min_silence_ms is not None
            or max_speech_seconds is not None
        ):
            config = replace(
                config,
                vad_threshold=config.vad_threshold
                if vad_threshold is None
                else vad_threshold,
                min_silence_ms=config.min_silence_ms
                if min_silence_ms is None
                else min_silence_ms,
                max_speech_seconds=(
                    config.max_speech_seconds
                    if max_speech_seconds is None
                    else max_speech_seconds
                ),
            )

        def decode(
            samples: np.ndarray, start: int, *, pad_end: bool = False
        ) -> Utterance | None:
            # 此处已裁掉 flush 补零并完成起音恢复，硬切的模型尾静音尚未加入。
            if _regular_pulses(samples):
                return None
            return self._decode(
                samples, start, offset_ms, track_id, speaker_id, pad_end=pad_end
            )

        verify_stream_vad(self._models_root)
        detector = self._vad.new_detector(config)
        if gain > 1:
            detector = LevelDetector(detector, config, gain)
        semantic_gate = None
        assessor = self._get_stream_semantic()
        if assessor is not None:
            analyzer = SoundscapeAnalyzer(
                assessor,
                window_seconds=policy.window_seconds,
                # 门控每次只评一个完整窗，hop 交给 SemanticActivityGate 控制。
                hop_seconds=policy.window_seconds,
                confidence_threshold=0.0,
            )
            semantic_gate = SemanticActivityGate(analyzer, policy)

        return TranscriptionStream(
            detector,
            decode,
            decode_at_limit=partial(decode, pad_end=True)
            if 5 <= config.max_speech_seconds <= 10
            else None,
            max_speech_seconds=config.max_speech_seconds,
            offset_ms=offset_ms,
            semantic_gate=semantic_gate,
            recover_onset=recover_onset,
        )

    def _load_cached_semantic(self) -> SemanticAssessor | None:
        files = stream_semantic_files(self._models_root)
        if files is None:
            return None
        return SemanticAssessor(
            *files,
            EngineConfig(num_threads=self._num_threads, max_speech_seconds=30),
        )

    def _review_semantic(self) -> SemanticAssessor:
        # 复核是显式请求，必须有语义正证据。开流时曾缺模型也允许本地补齐后重试。
        with self._semantic_lock:
            if self._stream_semantic is None:
                model = self._load_cached_semantic()
                if model is None:
                    raise ModelUnavailableError(
                        "复核背景对白需要本地 AudioSet 标签模型"
                    )
                self._stream_semantic = model
                self._stream_semantic_loaded = True
            return self._stream_semantic

    def _get_stream_semantic(self) -> SemanticAssessor | None:
        """首次开流才从缓存加载可选标签器，缺失或损坏时保留 VAD 和时长上限。"""
        if not self.stream_semantic:
            return None
        if self._stream_semantic_loaded:
            return self._stream_semantic
        warning = None
        with self._semantic_lock:
            if not self._stream_semantic_loaded:
                try:
                    self._stream_semantic = self._load_cached_semantic()
                except (ModelError, OSError, RuntimeError, ValueError) as exc:
                    warning = exc
                self._stream_semantic_loaded = True
        if warning is not None:
            logging.getLogger(__name__).warning(
                "流式语义门控不可用，已退回 VAD 和时长上限：%s", warning
            )
        return self._stream_semantic

    @contextmanager
    def _project_task(
        self, progress: ProgressCallback | None
    ) -> Iterator[ProgressTracker | None]:
        base = (
            self._tracker if progress is None else ProgressTracker(progress, ASR_STAGES)
        )
        tracker = base.fork(completed=("prepare",)) if base is not None else None
        if self._project_progress is None:
            yield tracker
            return
        # 嵌套调用只继承构造时的回调，不能把内部任务进度发给外部调用者。
        parent = getattr(self._project_progress, "tracker", None)
        self._project_progress.tracker = tracker
        try:
            yield tracker
        finally:
            self._project_progress.tracker = parent

    def review_uncovered_speech(
        self,
        project: Path | str,
        *,
        progress: ProgressCallback | None = None,
    ) -> tuple[Utterance, ...]:
        """只读复核对白和歌声选区之外的背景。候选保留工程时标，不作说话人归属。

        只使用本地已缓存的 VAD、标签器和识别器。返回的句子属于原背景轨，
        可能是残留或误判，不会写入工程，也不改变分轨及转写结果。
        """
        from .uncovered import review

        with self._project_task(progress) as tracker:
            return review(self, project, tracker)

    def transcribe_project(
        self,
        project: Path | str,
        *,
        write: bool = True,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """返回带逐轨字幕的工程。write=False 时只读。progress 只覆盖本次工程。"""
        write = boolean(write, "write")
        if self._project_progress is None:
            return write_project_transcript(self, project, write=write)
        with self._project_task(progress):
            return write_project_transcript(self, project, write=write)
