"""Lazy 16 kHz LibriMix witnesses, using the TorchAudio Conv-TasNet masking network."""

from __future__ import annotations

from pathlib import Path
from threading import RLock

import numpy as np

from ..errors import ModelError
from ..models.manifest import CONVTASNET_LIBRI2MIX, CONVTASNET_LIBRI3MIX
from ..models.sync import wideband_checkpoint


def _load(checkpoint: Path, sources: int = 3):
    import torch
    from torchaudio.models import ConvTasNet

    net = ConvTasNet(num_sources=sources, enc_kernel_size=32, msk_activate="relu")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    # Same noncausal architecture. Only the parameter names and the encoder /
    # decoder padding differ from Asteroid's published training implementation.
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
        # The residual after the last block is unused by both decoders.
        if key in {"masker.TCN.23.res_conv.weight", "masker.TCN.23.res_conv.bias"}:
            continue
        for old, new in names:
            key = key.replace(old, new)
        mapped[key] = tensor
    net.load_state_dict(mapped, strict=True)
    return net.eval()


class WidebandSeparator:
    def __init__(self, root: Path, download: bool, *, sources: int = 3):
        if sources not in (2, 3):
            raise ValueError("Expected a two- or three-speaker checkpoint")
        self.sources = sources
        self.asset = CONVTASNET_LIBRI2MIX if sources == 2 else CONVTASNET_LIBRI3MIX
        self.root = root
        self.download = download
        self._attempted = False
        self._net = None
        self._lock = RLock()

    @property
    def available(self) -> bool:
        if self._attempted:
            return self._net is not None
        return self.download or (self.root / self.asset.filename).is_file()

    def separate(self, audio: np.ndarray) -> np.ndarray | None:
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
                    return None
            if self._net is None:
                return None
            import torch
            from torch.nn import functional as F

            x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
            net = self._net
            with torch.inference_mode():
                # Asteroid uses valid frames and zero-pads the unrepresented tail.
                features = F.conv1d(x[None, None], net.encoder.weight, stride=16)
                masked = net.mask_generator(features) * features[:, None]
                y = F.conv_transpose1d(masked[0], net.decoder.weight, stride=16)[:, 0]
                raw = F.pad(y, (0, len(x) - y.shape[-1])).numpy()
        if not np.isfinite(raw).all():
            return None
        # Training is scale invariant. Restore the actual input level without
        # assigning the reconstruction residual to any of the proposed speakers.
        gains, _, rank, _ = np.linalg.lstsq(raw.T.astype(float), audio, rcond=None)
        if rank != self.sources or not np.isfinite(gains).all():
            return None
        return (raw * gains[:, None]).astype(np.float32)
