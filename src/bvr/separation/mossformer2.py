"""供已确认的双人重叠语音使用的显式离线接口。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import SupportsIndex

import numpy as np

from .._audio_clock import integer
from ..progress import ProgressCallback, ProgressEvent


class MossFormer2Separator:
    """用调用方指定的 16 kHz 固定版本 ONNX 权重分离两路匿名波形。

    初始化时校验文件并创建一个 CPU 会话，不访问模型缓存或网络。
    同一实例的并发请求只在推理单窗时串行。
    """

    def __init__(self, model_path: str | Path, *, num_threads: int = 2):
        from ._pair_kernel import PairKernel

        self._kernel = PairKernel(model_path, num_threads=num_threads)

    def separate(
        self,
        samples: np.ndarray,
        *,
        sample_rate: SupportsIndex,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """接收 16 kHz、[-1, 1] 的一维 float32 PCM，返回两份等长独立数组。

        需要调用方提前确认整段只有两名说话人，且共同发声。无法可靠拼接
        或缺乏双路信号时抛出 PairSeparationError，不返回部分音频。
        顺序由首个有声窗决定，不推断人数或身份，也不保证全程不换位。
        回调在本次调用的线程中执行，异常原样传出。取消在窗口边界和
        排队期间生效。最后一次进度通知表示两路校验完成。
        """
        from ._pair_kernel import SAMPLE_RATE, WINDOW_SAMPLES, check_cancel
        from ._pair_stitch import stitch_pair, window_starts

        if progress is not None and not callable(progress):
            raise TypeError("progress 必须是可调用对象")
        if cancel is not None and not isinstance(cancel, Event):
            raise TypeError("cancel 必须是 threading.Event")
        check_cancel(cancel)
        if integer(sample_rate, "sample_rate") != SAMPLE_RATE:
            raise ValueError("sample_rate 必须为 16000")
        if not issubclass(type(samples), np.ndarray) or np.ma.isMaskedArray(samples):
            raise TypeError("samples 必须是无掩码的 NumPy 数组")
        data = np.asarray(samples)
        if data.dtype.kind != "f" or data.dtype.itemsize != 4:
            raise TypeError("samples 必须是 float32")
        if data.ndim != 1:
            raise ValueError("samples 必须是单声道一维数组")
        # 在首次回调前复制。后续窗口、拼接和最终校验都使用同一份录音。
        x = data.astype(np.float32, order="C", copy=True)
        if x.size and not (-1 <= x.min() and x.max() <= 1):
            raise ValueError("samples 必须是 [-1, 1] 范围内的有限数值")
        check_cancel(cancel)

        def report(index: int, count: int) -> None:
            check_cancel(cancel)
            if progress is not None:
                progress(ProgressEvent("speech", "正在分离双人语音", index / count))
                check_cancel(cancel)

        def windows() -> Iterator[tuple[int, np.ndarray]]:
            for start in window_starts(len(x)):
                window = x[start : start + WINDOW_SAMPLES]
                if not np.any(window):
                    yield start, np.zeros((2, WINDOW_SAMPLES), dtype=np.float32)
                    continue
                if len(window) < WINDOW_SAMPLES:
                    window = np.pad(window, (0, WINDOW_SAMPLES - len(window)))
                yield start, self._kernel.run(window, cancel=cancel)

        pair = stitch_pair(x, windows(), before_window=report)
        check_cancel(cancel)
        if progress is not None:
            progress(ProgressEvent("speech", "双人语音分离完成", 1.0))
        return pair
