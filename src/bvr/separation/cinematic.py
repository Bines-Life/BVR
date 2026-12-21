"""CPU inference for the optional multilingual DnR BandIt v2 speech and music heads."""

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.nn import functional as F

from .bandit_weights import read_sections, unpack_gru


class CinematicSeparator:
    def __init__(self, path):
        w = self.weights = read_sections(path)
        self.grus = [unpack_gru(w, i) for i in range(16)]
        self.fc = w["seqFcW"].permute(0, 2, 1, 3).reshape(16, 128, 512)
        self.bands = w["bandMeta"].tolist()
        self.masks = w["maskMeta"].tolist()
        self.window = torch.hann_window(2048)
        self.scale = self.window.square().sum().sqrt()
        # The packed weights for the GRUs are no longer needed after decoding.
        for key in ("seqGruB", "seqGruWih", "seqGruWhh"):
            del w[key]

    def _features(self, spectrum):
        w = self.weights
        frames = torch.view_as_real(spectrum.T.contiguous())
        bands = []
        for i, (lo, width, offset, row) in enumerate(self.bands):
            features = frames[:, lo : lo + width].flatten(1)
            sl = slice(offset, offset + 2 * width)
            features = F.layer_norm(
                features, (2 * width,), w["bandSplitNormW"][sl], w["bandSplitNormB"][sl]
            )
            matrix = w["bandSplitFcW"][row : row + 128 * width].reshape(width, 128, 2)
            bands.append(
                F.linear(
                    features,
                    matrix.transpose(0, 1).reshape(128, -1),
                    w["bandSplitFcB"].view(-1, 128)[i],
                )
            )
        state = torch.stack(bands)
        for i, gru in enumerate(self.grus):
            norm = F.layer_norm(state, (128,), w["seqNormW"][i], w["seqNormB"][i])
            state = (
                (state + F.linear(gru(norm)[0], self.fc[i], w["seqFcB"][i]))
                .transpose(0, 1)
                .contiguous()
            )
        return state

    def _mask(self, state, head):
        w = self.weights
        bands = []
        for i, (_, width, bias, row) in enumerate(self.masks):
            norm = F.layer_norm(
                state[i], (128,), w[head + "NormW"][i], w[head + "NormB"][i]
            )
            hw = w[head + "HiddenW"][i].transpose(0, 1).reshape(512, 128)
            hidden = torch.tanh(F.linear(norm, hw, w[head + "HiddenB"][i]))
            ow = w[head + "OutputW"][row : row + 1024 * width].reshape(
                256, 4 * width, 2
            )
            logits = F.linear(
                hidden,
                ow.transpose(0, 1).reshape(4 * width, 512),
                w[head + "OutputB"][4 * bias : 4 * (bias + width)],
            )
            bands.append(
                torch.view_as_complex(
                    F.glu(logits, dim=-1).reshape(-1, width, 2).contiguous()
                )
            )
        mask = torch.cat(bands, dim=1)
        bins = w["freqBandBins"]
        valid = torch.arange(bins.shape[1]) < w["freqCounts"][:, None]
        return (
            (mask[:, bins.clamp_max(mask.shape[1] - 1)] * w["freqBandWeights"] * valid)
            .sum(-1)
            .T
        )

    @torch.inference_mode()
    def separate(self, audio):
        """Analyse one contextual 16 kHz block with the native 48 kHz model."""
        wave = torch.from_numpy(resample_poly(audio, 3, 1).astype(np.float32))
        spectrum = torch.stft(wave, 2048, 512, window=self.window, return_complex=True)
        state = self._features(spectrum / self.scale)
        result = []
        for head in ("speechMask", "musicMask"):
            signal = torch.istft(
                spectrum * self._mask(state, head),
                2048,
                512,
                window=self.window,
                length=len(wave),
            )
            result.append(resample_poly(signal.numpy(), 1, 3)[: len(audio)])
        return np.stack(result)
