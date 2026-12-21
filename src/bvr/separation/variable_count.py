"""Optional local WSJ variable-count separator. Its output is only a proposal."""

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

CONFIG = "9364e212204455ddf81d0b137fcc56a7d703796d96c781c96eccb99326008ea3"
CHECKPOINT = "ad11a043505b178d550691088427d87e6bcb8cab824dbc60c3c72866cd4f5a40"
MODEL_ID = "sr-corrnet-wsj-var-2-5spk"


class VariableCountSeparator:
    def __init__(self, root: Path):
        self.folder = root / MODEL_ID
        self._lock = RLock()
        self._model: SSInference | None = None
        self._attempted = False

    @property
    def available(self) -> bool:
        if self._attempted:
            return self._model is not None
        return (
            (self.folder / "config.yaml").is_file()
            and (self.folder / "model.pt").is_file()
            and find_spec("sr_corrnet") is not None
        )

    def separate(self, audio: np.ndarray) -> np.ndarray | None:
        """Use the model's own activity predictions; do not supply a speaker count."""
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

                x = resample_poly(audio, 1, 2)
                # Keep both boundaries inside a represented 8 kHz analysis frame.
                x = np.pad(x, (64, 64 + (-len(x)) % 64))
                with torch.inference_mode():
                    waves = self._model.process_waveform(torch.from_numpy(x))[
                        "waveforms"
                    ]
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
                y = y[norm > 0.005 * norm.max()]
                if len(y) < 2:
                    return None
                gains, _, rank, _ = np.linalg.lstsq(
                    y.T.astype(float), audio, rcond=None
                )
                if rank != len(y) or not np.isfinite(gains).all():
                    return None
                return (y * gains[:, None]).astype(np.float32)
            except (
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ):
                return None
