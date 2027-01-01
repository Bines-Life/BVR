"""惰性加载的 16 kHz LibriMix 参考分离器，基于 TorchAudio 的 Conv-TasNet 掩码网络喵。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from threading import RLock
from typing import Any

import numpy as np

from .._options import boolean
from ..errors import ModelError
from ..models.manifest import CONVTASNET_LIBRI2MIX, CONVTASNET_LIBRI3MIX
from ..models.storage import _verified_bytes
from ..models.sync import wideband_checkpoint


def _load(checkpoint: Path | BytesIO, sources: int = 3):
    """加载 Asteroid 训练好的 Conv-TasNet 权重，把参数名映射到 TorchAudio 后返回 eval 模式网络。"""
    import torch
    from torchaudio.models import ConvTasNet

    net = ConvTasNet(num_sources=sources, enc_kernel_size=32, msk_activate="relu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    # 架构一样都是非因果的，只是参数名和 encoder / decoder 的 padding 跟
    # Asteroid 公开的训练实现不同，所以要按这张表改名喵。
    names = (
        ("encoder.filterbank._filters", "encoder.weight"),
        ("decoder.filterbank._filters", "decoder.weight"),
        ("masker.bottleneck.0.", "mask_generator.input_norm."),
        ("masker.bottleneck.1.", "mask_generator.input_conv."),
        ("masker.TCN.", "mask_generator.conv_layers."),
        (".shared_block.", ".conv_layers."),
        (".res_conv.", ".res_out."),
        (".skip_conv.", ".skip_out."),
        ("masker.mask_net.0.", "mask_generator.output_prelu."),
        ("masker.mask_net.1.", "mask_generator.output_conv."),
        (".gamma", ".weight"),
        (".beta", ".bias"),
    )
    mapped = {}
    for key, tensor in state.items():
        # 最后一个 block 之后的残差两套 decoder 都用不到，直接跳过不加载。
        if key in {"masker.TCN.23.res_conv.weight", "masker.TCN.23.res_conv.bias"}:
            continue
        for old, new in names:
            key = key.replace(old, new)
        mapped[key] = tensor
    # strict=True：改名后必须完全对上，少一个参数就说明映射表错了。
    net.load_state_dict(mapped, strict=True)
    return net.eval()


class WidebandSeparator:
    """惰性加载的 Conv-TasNet 参考分离器，支持 2 路或 3 路说话人喵。"""

    def __init__(self, root: Path, download: bool, *, sources: int = 3):
        """校验路数并选定对应的 LibriMix 权重资产，网络本身推迟到首次调用才加载。"""
        if sources not in (2, 3):
            raise ValueError("Expected a two- or three-speaker checkpoint")
        self.sources = sources
        # 2 路和 3 路各有一套预训练权重，别拿错了。
        self.asset = CONVTASNET_LIBRI2MIX if sources == 2 else CONVTASNET_LIBRI3MIX
        self.root = root
        self.download = boolean(download, "download")
        self._attempted = False
        self._net: Any | None = None
        self._lock = RLock()

    @property
    def available(self) -> bool:
        """已尝试加载则以网络是否就绪为准；未尝试时看能否下载或本地已有权重文件。"""
        if self._attempted:
            return self._net is not None
        return self.download or (self.root / self.asset.filename).is_file()

    @property
    def has_local_weights(self) -> bool:
        """只做本地预检，首次实际读取时仍须校验内容，不触发下载或加载。"""
        with self._lock:
            if self._net is not None:
                return True
            try:
                return (self.root / self.asset.filename).is_file()
            except (OSError, ValueError):
                return False

    def separate_cached(self, audio: np.ndarray) -> np.ndarray | None:
        """仅用现有权重复核。失败不消耗常规分离的加载机会，不改变下载策略。"""
        with self._lock:
            if self._net is None:
                try:
                    with BytesIO(
                        _verified_bytes(self.root / self.asset.filename, self.asset)
                    ) as data:
                        net = _load(data, self.sources)
                except (
                    ImportError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    ModelError,
                    EOFError,
                    KeyError,
                    UnpicklingError,
                ):
                    return None
                if net is None:
                    return None
                self._net = net
                self._attempted = True
            return self._infer(audio)

    def separate(self, audio: np.ndarray) -> np.ndarray | None:
        """对波形做 Conv-TasNet 分离，返回 `(sources, len(audio))` 的提议数组；失败返回 `None`。"""
        with self._lock:
            if not self._attempted:
                self._attempted = True
                try:
                    path = wideband_checkpoint(
                        self.root, download=self.download, asset=self.asset
                    )
                    if path is not None:
                        self._net = _load(path, self.sources)
                except (ImportError, OSError, RuntimeError, ValueError, ModelError):
                    # 缺 torchaudio、下载失败或权重异常都当不可用处理。
                    return None
            if self._net is None:
                return None
            return self._infer(audio)

    def _infer(self, audio: np.ndarray) -> np.ndarray | None:
        """调用方已在锁内准备好网络，推理不再查找或下载权重。"""
        import torch
        from torch.nn import functional as F

        x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
        net = self._net
        if net is None:
            return None
        with torch.inference_mode():
            # Asteroid 用 valid 帧，未覆盖的尾部补零，这里手动复现同样的前向。
            features = F.conv1d(x[None, None], net.encoder.weight, stride=16)
            masked = net.mask_generator(features) * features[:, None]
            y = F.conv_transpose1d(masked[0], net.decoder.weight, stride=16)[:, 0]
            raw = F.pad(y, (0, len(x) - y.shape[-1])).numpy()
        if not np.isfinite(raw).all():
            return None
        # 训练时尺度不变，这里用最小二乘还原输入的真实电平，
        # 同时不把重建残差摊到任何一路提议说话人头上喵。
        gains, _, rank, _ = np.linalg.lstsq(raw.T.astype(float), audio, rcond=None)
        # rank 不足说明各路线性相关，结果不可信，宁可不给提议。
        if rank != self.sources or not np.isfinite(gains).all():
            return None
        return (raw * gains[:, None]).astype(np.float32)
