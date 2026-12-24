"""可选的本地 WSJ 变人数分离器喵。它的输出只当作一种提议，不是最终结论。"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import resample_poly

from ..models import file_sha256

if TYPE_CHECKING:
    from sr_corrnet import SSInference

# 固定校验和，防止加载到被换过或下坏的文件；MODEL_ID 同时是子目录名。
CONFIG = "9364e212204455ddf81d0b137fcc56a7d703796d96c781c96eccb99326008ea3"
CHECKPOINT = "ad11a043505b178d550691088427d87e6bcb8cab824dbc60c3c72866cd4f5a40"
MODEL_ID = "sr-corrnet-wsj-var-2-5spk"


class VariableCountSeparator:
    """sr-corrnet 变人数分离器的惰性加载封装，不可用或出错时一律返回 `None` 喵。"""

    def __init__(self, root: Path):
        """记录模型目录与并发锁；真正的加载推迟到第一次 `separate`。"""
        self.folder = root / MODEL_ID
        self._lock = RLock()
        self._model: SSInference | None = None
        # 只尝试加载一次，失败后不再反复重试拖慢流程。
        self._attempted = False

    @property
    def available(self) -> bool:
        """模型文件齐全且 `sr_corrnet` 可导入时返回 `True`；已尝试加载过则以实际结果为准。"""
        if self._attempted:
            return self._model is not None
        return (
            (self.folder / "config.yaml").is_file()
            and (self.folder / "model.pt").is_file()
            and find_spec("sr_corrnet") is not None
        )

    def separate(self, audio: np.ndarray) -> np.ndarray | None:
        """用模型自己的活动预测分离，不额外给说话人数；失败或结果不可信时返回 `None`。"""
        with self._lock:
            try:
                if not self.available:
                    return None
                if not self._attempted:
                    self._attempted = True
                    config, weights = (
                        self.folder / "config.yaml",
                        self.folder / "model.pt",
                    )
                    # 校验和不对就当作没有模型，别加载来路不明的权重。
                    if (
                        file_sha256(config) != CONFIG
                        or file_sha256(weights) != CHECKPOINT
                    ):
                        return None
                    from sr_corrnet import SSInference

                    self._model = SSInference.from_pretrained(
                        config=config, checkpoint_path=weights, device="cpu"
                    )
                if self._model is None:
                    return None
                import torch

                # 模型在 8 kHz 上工作，先 2 倍降采样。
                x = resample_poly(audio, 1, 2)
                # 两端各留 64 个点并补零到 64 的整数倍，让边界落在有表示的分析帧内。
                x = np.pad(x, (64, 64 + (-len(x)) % 64))
                with torch.inference_mode():
                    waves = self._model.process_waveform(torch.from_numpy(x))[
                        "waveforms"
                    ]
                # 只接受 2 到 5 路输出，其它数量不在支持范围。
                if not 2 <= len(waves) <= 5:
                    return None
                y = np.stack(
                    [
                        resample_poly(t.detach().cpu().numpy(), 2, 1)[
                            128 : 128 + len(audio)
                        ]
                        for t in waves
                    ]
                )
                if y.shape != (len(waves), len(audio)) or not np.isfinite(y).all():
                    return None
                norm = np.linalg.norm(y, axis=1)
                # 能量不到最大值 0.5% 的路基本是空轨，直接过滤掉。
                y = y[norm > 0.005 * norm.max()]
                if len(y) < 2:
                    return None
                # 最小二乘求增益，把各路的绝对电平还原回输入尺度。
                gains, _, rank, _ = np.linalg.lstsq(
                    y.T.astype(float), audio, rcond=None
                )
                # rank 不足说明各路基线性相关，不算有效分离。
                if rank != len(y) or not np.isfinite(gains).all():
                    return None
                return (y * gains[:, None]).astype(np.float32)
            except (
                # 模型推理里任何常见异常都吞掉当不可用，别把上层流程弄崩。
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ):
                return None
