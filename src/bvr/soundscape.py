"""按窗口切分的音效大类（family）及背景轨标签喵。"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from ._audio_clock import finite_real, integer, sample_grid, seconds
from ._soundscape_taxonomy import family_scores
from .audio import _sample_rate
from .semantic import SemanticAssessor


@dataclass(frozen=True)
class SoundscapeFrame:
    """单个时间窗的音效分类结果喵。

    ``family`` 是主打大类（可能为 ``"unknown"``），``confidence`` 是它对应的
    最高分；``speech_probability`` 单独保存语音分数，``events`` 与 ``scores``
    分别是原始标签 top5 和各 family 分数。
    """

    start: float
    end: float
    family: str
    confidence: float
    speech_probability: float
    events: tuple[tuple[str, float], ...] = ()
    scores: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class EventRegion:
    """把连续同类的帧合并后得到的事件区间喵。"""

    start: float
    end: float
    family: str
    confidence: float
    events: tuple[tuple[str, float], ...] = ()

    @property
    def duration(self) -> float:
        """区间时长（秒）。"""
        return self.end - self.start


class SoundscapeAnalyzer:
    """把背景音频切成带时间索引的音乐/动物/环境帧并分类喵。"""

    def __init__(
        self,
        assessor: SemanticAssessor,
        *,
        window_seconds: float = 2.0,
        hop_seconds: float = 1.0,
        confidence_threshold: float = 0.30,
        progress: Callable[[int, int], None] | None = None,
    ):
        """保存分析器参数；窗口和步长必须为正，否则直接抛 ``ValueError``喵。"""
        window_seconds = seconds(window_seconds, "window_seconds")
        hop_seconds = seconds(hop_seconds, "hop_seconds")
        if window_seconds <= 0 or hop_seconds <= 0:
            raise ValueError("soundscape window and hop must be positive")
        self.assessor = assessor
        self.window_seconds = float(window_seconds)
        self.hop_seconds = float(hop_seconds)
        # 最高 family 分数低于该阈值时统一判成 "unknown"。
        self.confidence_threshold = float(confidence_threshold)
        # 可选的逐帧进度回调，每算完一帧回调一次 `(已完成帧数, 总帧数)`喵。
        self.progress = progress

    def _family_scores(self, probabilities: dict[str, float]) -> dict[str, float]:
        return family_scores(probabilities)

    def frames(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[SoundscapeFrame]:
        """按步长输出每个时间格子的 ``SoundscapeFrame``，音频为空返回空列表喵。"""
        return list(self._iter_frames(samples, sample_rate))

    def _iter_frames(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        normalization: tuple[float, float] | None = None,
    ) -> Iterator[SoundscapeFrame]:
        """沿用同一时钟和窗口，只有告警复核可以在证据充足时提前结束。"""
        native = isinstance(self.assessor, SemanticAssessor)
        if native:
            sample_rate = _sample_rate(sample_rate)
        else:
            sample_rate = integer(sample_rate, "sample_rate")
            if not 1 <= sample_rate <= 768000:
                raise ValueError("sample_rate 必须为 1 至 768000 Hz 的整数")
        target, hop = sample_grid(
            self.window_seconds, self.hop_seconds, sample_rate, tagger=native
        )
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("音效分析需要一维单声道采样")
        # 整数时间格避免浮点除法在末尾多算一帧。首尾窗口尽量使用真实音频，
        # 补零只送入模型，标签和进度仍严格按原始采样时钟输出。
        frame_count = (len(audio) + hop - 1) // hop
        for index in range(frame_count):
            left = index * hop
            right = min(len(audio), left + hop)
            first = max(0, min(len(audio) - target, round((left + right - target) / 2)))
            window = audio[first : first + target]
            if normalization is not None:
                # 导出背景沿用混音的直流和增益。只复制当前窗口，补零不参与归一化。
                dc, gain = normalization
                window = np.subtract(window, dc, dtype=np.float32)
                window *= gain
            if len(window) < target:
                # 首尾窗口不足整窗时补零，模型输入长度必须固定。
                window = np.pad(window, (0, target - len(window)))
            probabilities = self.assessor.probabilities(window, sample_rate)
            # 额外复核须有可靠的竞争分数，损坏或非有限值不能当作无干扰。
            if normalization is not None and (
                not isinstance(probabilities, dict)
                or any(
                    not isinstance(label, str)
                    or not label.strip()
                    or not 0 <= finite_real(score, "标签概率") <= 1
                    for label, score in probabilities.items()
                )
            ):
                raise ValueError("导出背景的标签概率无效")
            scores = self._family_scores(probabilities)
            # speech 单独拎出来汇报，不参与后面「非语音 family」的竞争。
            speech = scores.pop("speech")
            family, confidence = max(scores.items(), key=lambda item: item[1])
            if not probabilities or confidence < self.confidence_threshold:
                family = "unknown"
            ranked_events = tuple(
                sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[
                    :5
                ]
            )
            yield SoundscapeFrame(
                start=left / sample_rate,
                end=right / sample_rate,
                family=family,
                confidence=float(confidence),
                speech_probability=float(speech),
                events=ranked_events,
                scores=tuple(scores.items()),
            )
            if self.progress is not None:
                self.progress(index + 1, frame_count)


def smooth_and_merge_frames(frames: list[SoundscapeFrame]) -> list[EventRegion]:
    """先抹掉孤立单帧的类别抖动，再把连续同类帧合成 ``EventRegion``喵。

    平滑规则：若某帧前后邻居同类、且和它自己不同，就把该帧改成邻居的类别。
    合并后的区间置信度取帧均值，``events`` 取区间内各标签的最大概率 top5。
    """
    if not frames:
        return []
    labels = [frame.family for frame in frames]
    smoothed = list(labels)
    # 只处理内部帧，首尾帧没有两侧邻居可对照，保持原样。
    for index in range(1, len(labels) - 1):
        if labels[index - 1] == labels[index + 1] != labels[index]:
            smoothed[index] = labels[index - 1]
    regions: list[EventRegion] = []
    start_index = 0
    for index in range(1, len(frames) + 1):
        # 超出末尾也要收口，所以循环会走到 len(frames) 这个哨兵下标。
        boundary = index == len(frames) or smoothed[index] != smoothed[start_index]
        if not boundary:
            continue
        family = smoothed[start_index]
        chunk = frames[start_index:index]
        confidence = sum(frame.confidence for frame in chunk) / len(chunk)
        events: dict[str, float] = {}
        for frame in chunk:
            for label, probability in frame.events:
                events[label] = max(events.get(label, 0.0), probability)
        regions.append(
            EventRegion(
                start=frames[start_index].start,
                end=frames[index - 1].end,
                family=family,
                confidence=float(confidence),
                events=tuple(
                    sorted(events.items(), key=lambda item: item[1], reverse=True)[:5]
                ),
            )
        )
        start_index = index
    return regions
