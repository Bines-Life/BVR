"""处理进度事件与分阶段进度跟踪喵。"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TextIO

# GUI 从子进程 stderr 里按前缀识别进度行，其他日志原样忽略。
PROGRESS_PREFIX = "BVR_PROGRESS "


@dataclass(frozen=True)
class ProgressEvent:
    """一次进度更新喵。

    ``fraction`` 是总体进度 0~1；``busy`` 为真表示当前阶段耗时无法细分，
    进度条应显示忙碌动画，此时 ``fraction`` 保留已完成阶段的百分比喵。
    """

    stage: str
    label: str
    fraction: float | None = None
    detail: str = ""
    busy: bool = False


ProgressCallback = Callable[[ProgressEvent], None]


def encode_progress(event: ProgressEvent) -> str:
    """把进度事件编码成单行 JSON，便于通过 stderr 传给 GUI喵。"""
    payload = {
        "stage": event.stage,
        "label": event.label,
        "fraction": event.fraction,
        "detail": event.detail,
        "busy": event.busy,
    }
    return PROGRESS_PREFIX + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    )


def decode_progress(line: str) -> ProgressEvent | None:
    """解析一行进度文本；不是进度行或字段不合法时返回 ``None``喵。"""
    text = line.strip()
    if not text.startswith(PROGRESS_PREFIX):
        return None
    try:
        payload = json.loads(text[len(PROGRESS_PREFIX) :])
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    stage = payload.get("stage")
    label = payload.get("label")
    if not isinstance(stage, str) or not isinstance(label, str):
        return None
    raw_fraction = payload.get("fraction")
    if raw_fraction is None:
        fraction = None
    elif isinstance(raw_fraction, bool) or not isinstance(raw_fraction, (int, float)):
        return None
    else:
        fraction = min(1.0, max(0.0, float(raw_fraction)))
    detail = payload.get("detail")
    busy = payload.get("busy")
    return ProgressEvent(
        stage=stage,
        label=label,
        fraction=fraction,
        detail=detail if isinstance(detail, str) else "",
        busy=busy if isinstance(busy, bool) else False,
    )


@dataclass(frozen=True)
class ProgressStage:
    """总体进度里一个阶段的键、显示名和权重喵。"""

    key: str
    label: str
    weight: float


class ProgressTracker:
    """把阶段内进度换算成总体进度并做节流喵。

    总体进度只增不减：某个阶段重复进入或局部进度回退时，已显示的百分比保持不变。
    回调为空时所有方法都是空操作，调用方不必到处判断喵。
    """

    MIN_INTERVAL_SECONDS = 0.08

    def __init__(
        self,
        callback: ProgressCallback | None,
        stages: Sequence[ProgressStage],
    ) -> None:
        self._callback = callback
        self._stages = {stage.key: stage for stage in stages}
        self._weights = {stage.key: max(0.0, float(stage.weight)) for stage in stages}
        self._total = sum(self._weights.values()) or 1.0
        self._completed: set[str] = set()
        self._active: str | None = None
        self._overall = 0.0
        self._last_emitted = 0.0
        self._last_signature: tuple[object, ...] | None = None

    def fork(self, *, completed: Sequence[str] = ()) -> ProgressTracker:
        """沿用回调和阶段权重，为独立任务重建进度，不重复发送已完成阶段的事件。"""
        task = ProgressTracker(self._callback, tuple(self._stages.values()))
        task._completed.update(key for key in completed if key in task._stages)
        task._overall = sum(task._weights[key] for key in task._completed) / task._total
        return task

    @property
    def active_stage(self) -> str | None:
        """当前正在进行的阶段键，没有则为 ``None``喵。"""
        return self._active

    def start(self, key: str, *, detail: str = "") -> None:
        """开始一个阶段，发出该阶段 0% 的事件喵。"""
        if key not in self._stages or key in self._completed:
            return
        self._active = key
        self._emit(key, 0.0, detail=detail, force=True)

    def update(
        self,
        key: str,
        fraction: float | None,
        *,
        detail: str = "",
        force: bool = False,
    ) -> None:
        """报告阶段内局部进度；``fraction=None`` 表示该步骤耗时无法细分喵。"""
        if key not in self._stages or key in self._completed:
            return
        self._active = key
        self._emit(key, fraction, detail=detail, force=force)

    def finish(self, key: str, *, detail: str = "") -> None:
        """结束一个阶段并发出该阶段 100% 的事件喵。"""
        if key not in self._stages or key in self._completed:
            return
        self._active = key
        self._completed.add(key)
        try:
            self._emit(key, 1.0, detail=detail, force=True)
        finally:
            if self._active == key:
                self._active = None

    def _overall_for(self, key: str, fraction: float | None) -> float:
        if fraction is None:
            return self._overall
        completed_weight = sum(
            weight
            for other, weight in self._weights.items()
            if other in self._completed and other != key
        )
        weight = self._weights.get(key, 0.0)
        bounded = min(1.0, max(0.0, float(fraction)))
        candidate = (completed_weight + weight * bounded) / self._total
        return max(self._overall, min(1.0, candidate))

    def _emit(
        self,
        key: str,
        fraction: float | None,
        *,
        detail: str,
        force: bool,
    ) -> None:
        if self._callback is None:
            return
        previous = self._overall
        overall = round(self._overall_for(key, fraction), 4)
        self._overall = overall
        stage = self._stages[key]
        event = ProgressEvent(
            stage=key,
            label=stage.label,
            fraction=overall,
            detail=detail,
            busy=fraction is None,
        )
        signature: tuple[object, ...] = (
            key,
            round(overall, 4),
            detail,
            fraction is None,
        )
        now = time.monotonic()
        if not force:
            if signature == self._last_signature:
                return
            if (
                fraction is not None
                and now - self._last_emitted < self.MIN_INTERVAL_SECONDS
                and abs(overall - previous) < 0.01
            ):
                return
        self._last_signature = signature
        self._last_emitted = now
        try:
            self._callback(event)
        except (BrokenPipeError, OSError, ValueError):
            # 进度只是展示用途，写进度失败不能打断真正处理。
            return


class StderrProgress:
    """把进度事件写到 stderr 的回调：终端单行刷新，管道输出结构化行喵。"""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        human: bool | None = None,
    ) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._human = self._stream.isatty() if human is None else human
        self._started = time.monotonic()
        self._width = 0
        self._printed = False

    def __call__(self, event: ProgressEvent) -> None:
        if not self._human:
            print(encode_progress(event), file=self._stream, flush=True)
            return
        elapsed = time.monotonic() - self._started
        minutes, seconds = divmod(int(elapsed), 60)
        text = event.label
        if event.detail:
            text += f" · {event.detail}"
        if event.busy or event.fraction is None:
            percent = "…"
        else:
            percent = f"{event.fraction * 100:.0f}%"
        line = f"{text}  {percent}  {minutes:02d}:{seconds:02d}"
        padding = max(0, self._width - len(line))
        self._stream.write("\r" + line + " " * padding)
        self._stream.flush()
        self._width = len(line)
        self._printed = True

    def close(self) -> None:
        """终端模式收尾换行，避免后续日志接在同一行喵。"""
        if self._human and self._printed:
            self._stream.write("\n")
            self._stream.flush()
            self._printed = False
