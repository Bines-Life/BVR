"""流式转写的语义安全切段门控喵。

只把高置信度的“纯背景”和“纯音乐”当作可以收口的候选。说话、带音乐说话、
歌声以及分数处于模糊区间的窗口都继续交给 VAD，达到单段上限时再由硬切兜底。
确认完成后切点回退到首个安全窗结束处，由流层把尾随音频重新交给 VAD 判定。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..semantic import SemanticAssessor
from ..soundscape import SoundscapeAnalyzer, SoundscapeFrame
from ._numbers import finite_real, integer, seconds


class SemanticCutKind(str, Enum):
    """允许提前收口的两类语义安全区域喵。"""

    BACKGROUND = "background"
    MUSIC = "music"


@dataclass(frozen=True)
class SemanticCutPolicy:
    """流式语义门控的窗口、阈值与确认次数喵。"""

    # 语义模型按 1 秒窗看内容，每 0.5 秒重新评估一次，兼顾稳定性和收口延迟。
    window_seconds: float = 1.0
    hop_seconds: float = 0.5
    # 说话或歌声达到任一门限就视为不安全，不能触发切段。实测带音乐的说话声
    # 会让语音概率偶尔掉到 0.2 附近，所以安全门限比“检测到语音”的门限更低。
    speech_threshold: float = 0.15
    singing_threshold: float = 0.15
    # 音乐分数达到门限才算纯音乐；低于背景门限且没有语音/歌声才算纯背景。
    # 两个门限之间留出模糊带，模型拿不准时继续收集。
    music_threshold: float = 0.50
    background_music_threshold: float = 0.25
    # 连续多少个同类别的重叠窗口都判为安全后才收口，避免呼吸声、起音阶段或
    # 带音乐说话时模型短暂掉分被误切。
    min_safe_windows: int = 4
    # 当前 VAD 段至少持续这么久才允许语义提前收口，避免切出过短碎片。
    min_active_seconds: float = 1.0

    def __post_init__(self) -> None:
        """校验窗口和概率阈值，配置错误时立刻抛 ``ValueError``喵。"""
        # 固定为 Python 标量，避免 NumPy 窄整数与采样率相乘时回绕。
        for name in ("window_seconds", "hop_seconds", "min_active_seconds"):
            object.__setattr__(self, name, seconds(getattr(self, name), name))
        object.__setattr__(
            self, "min_safe_windows", integer(self.min_safe_windows, "min_safe_windows")
        )
        if self.window_seconds < 1 / 16000:
            raise ValueError("window_seconds 至少需要一个 16 kHz 采样")
        if not 1 / 16000 <= self.hop_seconds <= self.window_seconds:
            raise ValueError("hop_seconds 至少需要一个采样且不超过 window_seconds")
        # 与滚动缓冲使用同一个采样时钟。否则窗口向上舍入后，分析器可能
        # 把一个窗再次拆成两帧，甚至对长度为零的切片运行推理。
        for name in ("window_seconds", "hop_seconds"):
            object.__setattr__(self, name, round(getattr(self, name) * 16000) / 16000)
        for name in (
            "speech_threshold",
            "singing_threshold",
            "music_threshold",
            "background_music_threshold",
        ):
            value = finite_real(getattr(self, name), name)
            object.__setattr__(self, name, value)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 必须在 0 到 1 之间")
        if self.background_music_threshold >= self.music_threshold:
            raise ValueError(
                "background_music_threshold 必须小于 music_threshold，给模糊区间留空间"
            )
        if self.min_safe_windows < 1:
            raise ValueError("min_safe_windows 至少为 1")
        if self.min_active_seconds < 0:
            raise ValueError("min_active_seconds 不能为负数")

    def _check_tagger_window(self) -> None:
        # 固定的 AudioSet 模型在 1359 点时报卷积输入形状错误，1360 点能输出 527 类。
        if round(self.window_seconds * 16000) < 1360:
            raise ValueError("window_seconds 对 AudioSet 至少需要 1360 个采样（85 ms）")


@dataclass(frozen=True)
class SemanticCut:
    """一次允许提前收口的安全判定喵。"""

    kind: SemanticCutKind
    # 从当前处理位置回退多少采样点，切点落在第一个安全窗结束处；
    # 数值不保证是 VAD 整帧的整数倍，流层会再向下对齐到整帧边界。
    trailing_samples: int = 0


def classify_semantic_frame(
    frame: SoundscapeFrame, policy: SemanticCutPolicy
) -> SemanticCutKind | None:
    """把一个语义窗口映射成安全收口类别，无法确认时返回 ``None``喵。"""
    scores = dict(frame.scores)
    speech = float(frame.speech_probability)
    singing = float(scores.get("singing", 0.0))
    music = float(scores.get("music", 0.0))
    # 只要语音或歌声达到门限，就按含人声处理；宁可继续等，也不在说话中切。
    if speech >= policy.speech_threshold or singing >= policy.singing_threshold:
        return None
    if music >= policy.music_threshold:
        return SemanticCutKind.MUSIC
    if music <= policy.background_music_threshold:
        return SemanticCutKind.BACKGROUND
    # 音乐分数落在模糊带里，说明模型无法确认是纯背景还是纯音乐。
    return None


class SemanticActivityGate:
    """维护滚动音频窗，连续确认同类安全内容后给流式 VAD 一个收口信号喵。

    门控只负责判断“当前能否安全收口”，不改变 VAD 的逐帧状态。确认期间要求
    连续窗口都判为同一种安全类别（纯音乐或纯背景），在两类之间来回跳变说明
    内容在变化或分类不稳，会重新计数。每次成功触发后会解除武装，直到重新看到
    含语音/歌声或模糊内容才再次允许收口。这样持续底噪只会触发一次提前收口，
    不会每半个窗口反复切出空字幕。
    """

    def __init__(
        self,
        analyzer: SoundscapeAnalyzer,
        policy: SemanticCutPolicy | None = None,
        *,
        sample_rate: int = 16000,
    ) -> None:
        """保存窗口分析器与策略，并初始化滚动缓冲和确认状态喵。"""
        if sample_rate != 16000:
            raise ValueError("流式语义门控需要 16000 Hz 输入")
        self._policy = policy or SemanticCutPolicy()
        self._sample_rate = sample_rate
        # 门控每次只评一个完整窗，分析器窗口和步长必须与策略一致；不一致时用同一
        # 个 assessor 重建一个单窗分析器，避免调用方误传默认的 2 秒窗配置。
        if isinstance(getattr(analyzer, "assessor", None), SemanticAssessor):
            self._policy._check_tagger_window()
        if (
            analyzer.window_seconds
            == analyzer.hop_seconds
            == self._policy.window_seconds
        ):
            self._analyzer = analyzer
        else:
            self._analyzer = SoundscapeAnalyzer(
                analyzer.assessor,
                window_seconds=self._policy.window_seconds,
                hop_seconds=self._policy.window_seconds,
                confidence_threshold=0.0,
            )
        self._window_samples = max(1, round(self._policy.window_seconds * sample_rate))
        self._hop_samples = max(1, round(self._policy.hop_seconds * sample_rate))
        self._chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self._total_samples = 0
        self._since_eval = 0
        self._consecutive_safe = 0
        self._safe_kind: SemanticCutKind | None = None
        self._armed = True
        self._last_kind: SemanticCutKind | None = None
        self._active_start_sample: int | None = None
        self._safe_run_end_sample: int | None = None
        self._min_active_samples = max(
            0, round(self._policy.min_active_seconds * sample_rate)
        )

    @property
    def armed(self) -> bool:
        """当前是否允许再次触发安全收口喵。"""
        return self._armed

    @property
    def last_kind(self) -> SemanticCutKind | None:
        """最近一次窗口的语义分类结果，``None`` 表示不安全或不确定喵。"""
        return self._last_kind

    @property
    def max_trailing_samples(self) -> int:
        """一次确认最多需要回退多少采样点，供流层限制重放缓冲喵。

        相邻两次评估最多间隔一个 hop 再加一帧取整误差，VAD 帧固定为 512 点。
        """
        return max(0, self._policy.min_safe_windows - 1) * (self._hop_samples + 512)

    def reset_segment(self) -> None:
        """标记当前 VAD 段已结束，下一次活动帧从头开始确认喵。

        自然端点由 ``accept(active=False)`` 重置；达到单段上限被强制收口时
        VAD 会继续处于活动状态，需要调用本方法让门控对齐新的语音段边界。
        已解除武装的状态保持不变，避免持续底噪反复切出空字幕。
        """
        self._since_eval = 0
        self._consecutive_safe = 0
        self._safe_kind = None
        self._active_start_sample = None
        self._safe_run_end_sample = None

    def accept(self, frame: np.ndarray, *, active: bool) -> SemanticCut | None:
        """喂入一帧 PCM 并返回收口类别；未满足条件时返回 ``None``喵。

        ``active`` 为假时只更新滚动缓冲，不运行语义模型。VAD 当前没有语音段时
        不需要语义收口，这样正常静音和自然端点不会额外消耗推理时间。
        """
        samples = np.asarray(frame, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("流式语义门控只接受一维 PCM")
        if len(samples) == 0:
            return None
        frame_start_sample = self._total_samples
        self._append(samples)
        self._total_samples += len(samples)
        if not active:
            # 新的语音段要从头确认，不能沿用上一段的安全计数。
            self.reset_segment()
            return None
        if self._active_start_sample is None:
            self._active_start_sample = frame_start_sample
        self._since_eval += len(samples)
        if (
            self._buffered_samples < self._window_samples
            or self._since_eval < self._hop_samples
        ):
            return None
        self._since_eval %= self._hop_samples
        frames = self._analyzer.frames(
            self._current_window(), sample_rate=self._sample_rate
        )
        if not frames:
            self._consecutive_safe = 0
            self._safe_kind = None
            self._safe_run_end_sample = None
            self._last_kind = None
            return None
        observed = frames[0]
        # 模型没有返回任何标签时按无法确认处理，别把空结果误判成纯背景。
        kind = (
            classify_semantic_frame(observed, self._policy) if observed.events else None
        )
        self._last_kind = kind
        if kind is None:
            # 看到含人声或模糊内容后重新武装，下一段纯背景/纯音乐才能再收口。
            self._consecutive_safe = 0
            self._safe_kind = None
            self._safe_run_end_sample = None
            self._armed = True
            return None
        if not self._armed:
            self._consecutive_safe = 0
            self._safe_kind = None
            self._safe_run_end_sample = None
            return None
        if self._consecutive_safe and kind is not self._safe_kind:
            # 纯音乐和纯背景之间来回跳变说明内容在变化或模型不确定，重新确认。
            self._consecutive_safe = 0
            self._safe_run_end_sample = None
        if self._consecutive_safe == 0:
            # 记下第一个安全窗的结束位置，确认完成后把切点回退到这里。
            self._safe_kind = kind
            self._safe_run_end_sample = self._total_samples
        self._consecutive_safe = min(
            self._consecutive_safe + 1, self._policy.min_safe_windows
        )
        if self._consecutive_safe < self._policy.min_safe_windows:
            return None
        active_start = (
            self._active_start_sample
            if self._active_start_sample is not None
            else frame_start_sample
        )
        if self._total_samples - active_start < self._min_active_samples:
            return None
        cut_sample = self._safe_run_end_sample
        if cut_sample is None:
            cut_sample = self._total_samples
        cut_sample = max(cut_sample, active_start + self._min_active_samples)
        cut_sample = min(cut_sample, self._total_samples)
        trailing_samples = self._total_samples - cut_sample
        self._consecutive_safe = 0
        self._safe_kind = None
        self._safe_run_end_sample = None
        self._armed = False
        # 收口后下一帧属于新的 VAD 段，重新等待活动帧并从头累计确认时间。
        self._active_start_sample = None
        self._since_eval = 0
        return SemanticCut(kind=kind, trailing_samples=trailing_samples)

    def _append(self, samples: np.ndarray) -> None:
        """把新采样追加进滚动缓冲，并丢掉超过窗口长度的最旧数据喵。"""
        self._chunks.append(samples.copy())
        self._buffered_samples += len(samples)
        while self._buffered_samples > self._window_samples:
            oldest = self._chunks[0]
            overflow = self._buffered_samples - self._window_samples
            if len(oldest) <= overflow:
                self._chunks.popleft()
                self._buffered_samples -= len(oldest)
            else:
                self._chunks[0] = oldest[overflow:].copy()
                self._buffered_samples -= overflow

    def _current_window(self) -> np.ndarray:
        """返回按时间顺序排列的最近一个完整语义窗口喵。"""
        if len(self._chunks) == 1:
            return self._chunks[0]
        return np.concatenate(tuple(self._chunks))
