"""为流式自然端点保存尚未解码的起音，只读取真实的输入采样。"""

from __future__ import annotations

from collections import deque

import numpy as np

# 16 kHz 下完整的 100 ms。不足一个窗口时不拼接，也不补零。
_LEAD = 1600


class OnsetHistory:
    """缓存最近若干帧，VAD 确认起音时另存一份前缀，长句也无需保留整段录音。"""

    def __init__(self, frames: int) -> None:
        self._recent: deque[np.ndarray] = deque(maxlen=frames)
        self._end = 0
        self._saved: tuple[int, np.ndarray] | None = None

    def clear(self) -> None:
        self._recent.clear()
        self._saved = None

    def append(self, start: int, frame: np.ndarray) -> None:
        if start != self._end:
            self.clear()
        self._recent.append(frame.copy())
        self._end = start + len(frame)

    def _before(self, start: int) -> np.ndarray | None:
        """逐帧向前找，避免复制整条缓冲区或引用调用方的大块 PCM。"""
        if start > self._end:
            return None
        end = self._end
        pieces = []
        for frame in reversed(self._recent):
            left = end - len(frame)
            if left < start:
                pieces.append(frame[max(0, start - _LEAD - left) : start - left])
            if left <= start - _LEAD:
                return np.concatenate(pieces[::-1])
            end = left
        return None

    def remember(self, start: int) -> None:
        lead = self._before(start)
        self._saved = None if lead is None else (start, lead)

    def extend(
        self,
        samples: np.ndarray,
        start: int,
        consumed: int,
        limit: int | None,
    ) -> tuple[np.ndarray, int]:
        """仅扩展普通单窗。原段无变化量或前缀反而更响时，避免带入独立声音。"""
        if (
            start - _LEAD < consumed
            or len(samples) < _LEAD
            or (limit is not None and len(samples) + _LEAD > limit)
        ):
            return samples, start
        lead: np.ndarray | None
        if self._saved is not None and self._saved[0] == start:
            lead = self._saved[1]
        else:
            # 有的检测器直到端点才提供起点，仍在近期帧内时可以回看。
            lead = self._before(start)
        if lead is None:
            return samples, start
        power = np.var(samples, dtype=np.float64)
        if power <= 0 or np.mean(np.square(lead, dtype=np.float64)) > power:
            return samples, start
        return np.concatenate((lead, samples)), start - _LEAD
