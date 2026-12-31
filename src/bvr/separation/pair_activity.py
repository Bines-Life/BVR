"""已知两人时，独立于强制人数聚类读取本地 pyannote 活动证据。"""

from __future__ import annotations

import os
import stat
import threading
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..adaptive_diarization.runtime import _SegmentationWindows
from ..errors import ModelError
from ..models import PYANNOTE_SEGMENTATION_MODEL

# 固定到清单中的 pyannote-segmentation-3.0，10 秒一窗，帧中心与波形同轴。
_RATE = 16000
_WINDOW = 10 * _RATE
_SHIFT = 270
_FIELD = 991
_FRAMES = 589
_METADATA = {
    "sample_rate": str(_RATE),
    "window_size": str(_WINDOW),
    "receptive_field_size": str(_FIELD),
    "receptive_field_shift": str(_SHIFT),
    "num_speakers": "3",
    "num_classes": "7",
    "powerset_max_classes": "2",
}
_CENTERS = _FIELD // 2 + np.arange(_FRAMES) * _SHIFT


def valid_pair_activity(reading: object, count: int, size: int, offset: int) -> bool:
    """不能将缺失或截断的活动区间当作静音，三个槽位都要保留。"""
    if (
        not isinstance(reading, tuple)
        or len(reading) != 3
        or count < 1
        or size < 1
        or offset < 0
        or size + offset > _WINDOW
    ):
        return False
    labels, centers, hop = reading
    expected = _CENTERS[(_CENTERS >= offset) & (_CENTERS < offset + size)] - offset
    return bool(
        expected.size
        and isinstance(hop, (float, np.floating))
        and abs(float(hop) * _RATE - _SHIFT) <= 1e-4
        and isinstance(centers, np.ndarray)
        and not np.ma.isMaskedArray(centers)
        and centers.dtype.kind in "iu"
        and np.array_equal(centers, expected)
        and isinstance(labels, np.ndarray)
        and not np.ma.isMaskedArray(labels)
        and labels.dtype.kind in "biuf"
        and labels.shape == (count, len(expected), 3)
        and np.all((labels == 0) | (labels == 1))
        and np.all(labels.sum(axis=2) <= 2)
    )


class PairActivity:
    """首次需要时按清单校验和加载分段模型，失败后允许在下次调用时重试。"""

    def __init__(self, path: Path, num_threads: int, provider: str):
        self._path = path.absolute()
        self._threads = num_threads
        self._provider = provider
        self._lock = threading.Lock()
        self._runtime: _SegmentationWindows | None = None

    def _load(self) -> _SegmentationWindows:
        asset = PYANNOTE_SEGMENTATION_MODEL
        # 使用校验过的同一份字节建会话，避免二次开路径时读成另一份模型。
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(self._path, flags)
        try:
            state = os.fstat(fd)
            if not stat.S_ISREG(state.st_mode) or state.st_size != asset.size:
                raise ModelError("分段模型大小或类型异常")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(asset.size + 1)
        finally:
            os.close(fd)
        if len(data) != asset.size or sha256(data).hexdigest() != asset.sha256:
            raise ModelError("分段模型校验失败")
        try:
            return _SegmentationWindows(
                data,
                num_threads=self._threads,
                provider=self._provider,
                expected_frames=_FRAMES,
                expected_metadata=_METADATA,
            )
        except (AttributeError, IndexError, TypeError, KeyError) as exc:
            raise ModelError("分段模型的输入输出或元数据不完整") from exc

    def read(
        self, signals: list[np.ndarray], offset: int
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        if (
            type(offset) is not int
            or not 0 <= offset < _WINDOW
            or not isinstance(signals, (list, tuple))
            or not signals
            or not isinstance(signals[0], np.ndarray)
            or signals[0].ndim != 1
        ):
            return None
        size = len(signals[0])
        if not 0 < size <= _WINDOW - offset or any(
            not isinstance(s, np.ndarray)
            or np.ma.isMaskedArray(s)
            or s.shape != (size,)
            or s.dtype.kind not in "fi"
            or not np.isfinite(s).all()
            or (
                s.dtype.kind == "f"
                and s.itemsize > 4
                and np.any(np.abs(s) > np.finfo(np.float32).max)
            )
            for s in signals
        ):
            return None
        try:
            with self._lock:
                if self._runtime is None:
                    self._runtime = self._load()
                runtime = self._runtime
            result = runtime.local_activity(signals, offset)
        except (ModelError, OSError, ValueError, RuntimeError, OverflowError):
            return None
        return (
            result if valid_pair_activity(result, len(signals), size, offset) else None
        )
