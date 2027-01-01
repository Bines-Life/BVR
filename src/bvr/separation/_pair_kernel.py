"""仅从指定的本地 MossFormer2 ONNX 权重运行一窗两路分离。"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event, RLock
from typing import NamedTuple

import numpy as np

from .._audio_clock import integer
from .._paths import absolute_path, existing_path, raw_path
from ..errors import BvrError, ModelError, ModelUnavailableError, PipelineCancelledError
from ..models.storage import _verified_bytes

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 4 * SAMPLE_RATE


class _Weights(NamedTuple):
    key: str
    size: int
    sha256: str


# 仅用于校验调用方提供的文件，不加入可下载模型清单。
_WEIGHTS = _Weights(
    "mossformer2_ss_16k",
    245_120_037,
    "54f956bd96736b6f8713d6d31599c31f12cfe591875768088cbe893193f7f1b6",
)


def _load_bytes(model_path: str | Path) -> bytes:
    if not issubclass(type(model_path), (str, Path)):
        raise TypeError("model_path 必须是本地文件路径")
    try:
        # Path 会折叠字符串末尾的 / 和 /.，先保留原始文件访问语义。
        raw = os.fspath(model_path)
        if os.path.basename(raw) in ("", ".", "..") or "\0" in raw:
            raise ValueError("需要模型文件路径")
        path, info = existing_path(absolute_path(raw_path(model_path).expanduser()))
        if not stat.S_ISREG(info.st_mode):
            raise ModelError("MossFormer2 需要普通模型文件")
        return _verified_bytes(path, _WEIGHTS)
    except FileNotFoundError as exc:
        raise ModelUnavailableError("未找到指定的 MossFormer2 模型") from exc
    except ModelError:
        raise
    except (BvrError, OSError, RuntimeError, ValueError) as exc:
        raise ModelError("无法读取指定的 MossFormer2 模型") from exc


def _tensor(nodes, name: str, rows: int) -> bool:
    if not isinstance(nodes, (list, tuple)) or len(nodes) != 1:
        return False
    node = nodes[0]
    return (
        node.name == name
        and node.type == "tensor(float)"
        and isinstance(node.shape, (list, tuple))
        and all(type(n) is int for n in node.shape)
        and tuple(node.shape) == (rows, WINDOW_SAMPLES)
    )


def check_cancel(cancel: Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise PipelineCancelledError("双人分离任务已取消")


class PairKernel:
    """CPU 单窗推理，num_threads 取 1 至 32。每个实例只创建一个会话。"""

    def __init__(self, model_path: str | Path, *, num_threads: int = 2):
        threads = integer(num_threads, "num_threads")
        if not 1 <= threads <= 32:
            raise ValueError("num_threads 须为 1 到 32 的整数")
        weights = _load_bytes(model_path)
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            session = ort.InferenceSession(
                weights, sess_options=options, providers=["CPUExecutionProvider"]
            )
            valid = (
                session.get_providers() == ["CPUExecutionProvider"]
                and _tensor(session.get_inputs(), "mix", 1)
                and _tensor(session.get_outputs(), "sources", 2)
            )
        except Exception as exc:
            raise ModelError("无法初始化 MossFormer2 ONNX 会话") from exc
        if not valid:
            raise ModelError("MossFormer2 执行后端或输入输出规格不符")
        self._session = session
        self._lock = RLock()

    @contextmanager
    def _turn(self, cancel: Event | None) -> Iterator[None]:
        check_cancel(cancel)
        timeout = -1 if cancel is None else 0.05
        try:
            while not self._lock.acquire(timeout=timeout):
                check_cancel(cancel)
            check_cancel(cancel)
            yield
        finally:
            # 与 BVRPipeline 一致，覆盖刚拿到锁就被中断的情形。
            # 在等待中取消时，RLock 不会释放其他线程持有的锁。
            with suppress(RuntimeError):
                self._lock.release()

    def run(self, window: np.ndarray, *, cancel: Event | None = None) -> np.ndarray:
        """输入 64000 点 16 kHz 单声道，原样返回两路模型信号，不在此做增益或拼接。"""
        if not issubclass(type(window), np.ndarray) or np.ma.isMaskedArray(window):
            raise TypeError("window 必须是无掩码的 NumPy 数组")
        samples = np.asarray(window)
        if samples.dtype.kind != "f" or samples.dtype.itemsize != 4:
            raise TypeError("window 必须是 float32")
        if samples.shape != (WINDOW_SAMPLES,):
            raise ValueError("window 必须是 64000 点一维数组")
        # 同时支持只读、跨步、非本机端序的输入，避免运行时持有调用方的缓冲区。
        batch = samples.astype(np.float32, order="C", copy=True)[None, :]
        if not np.isfinite(batch).all():
            raise ValueError("window 必须只含有限值")
        with self._turn(cancel):
            try:
                outputs = self._session.run(["sources"], {"mix": batch})
            except Exception as exc:
                raise ModelError("MossFormer2 分离失败") from exc
            check_cancel(cancel)
            if type(outputs) not in (list, tuple) or len(outputs) != 1:
                raise ModelError("MossFormer2 应返回一个输出张量")
            result = outputs[0]
            if (
                type(result) is not np.ndarray
                or result.dtype != np.float32
                or result.shape != (2, WINDOW_SAMPLES)
                or not np.isfinite(result).all()
            ):
                raise ModelError("MossFormer2 输出必须为有限的 (2, 64000) float32 数组")
            return result.copy()
