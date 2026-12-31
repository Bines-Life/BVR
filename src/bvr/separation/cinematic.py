"""可选的 BandIt v2 多语种语音/音乐双头模型 CPU 推理喵。"""

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.nn import functional as F

from .bandit_weights import read_sections, unpack_gru


class CinematicSeparator:
    """BandIt v2 语音与音乐分离器，固定 16 层 GRU，原生以 48 kHz 处理。"""

    def __init__(self, path):
        """从权重文件解码全部 section，并预建 16 层 GRU 和输出全连接层。"""
        w = self.weights = read_sections(path)
        self.grus = [unpack_gru(w, i) for i in range(16)]
        # seqFcW 是打包布局，permute 后重排成 (层, 128, 512) 的线性层权重。
        self.fc = w["seqFcW"].permute(0, 2, 1, 3).reshape(16, 128, 512)
        self.bands = w["bandMeta"].tolist()
        self.masks = w["maskMeta"].tolist()
        # STFT 用 2048 点 Hann 窗，scale 用来做合成前的能量归一。
        self.window = torch.hann_window(2048)
        self.scale = self.window.square().sum().sqrt()
        # 解码完 GRU 后打包权重就没用了，删掉省内存喵。
        for key in ("seqGruB", "seqGruWih", "seqGruWhh"):
            del w[key]

    def _features(self, spectrum):
        """把复数 STFT 频谱按 band 切分、归一化后过 16 层双向 GRU，返回序列特征。"""
        w = self.weights
        # 复数转成最后一维为 2 的实数表示，方便按 band 展平。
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
            # 每层先 LayerNorm 再进 GRU，最后加残差并过该层专属的 fc。
            norm = F.layer_norm(state, (128,), w["seqNormW"][i], w["seqNormB"][i])
            state = (
                (state + F.linear(gru(norm)[0], self.fc[i], w["seqFcB"][i]))
                .transpose(0, 1)
                .contiguous()
            )
        return state

    def _mask(self, state, head):
        """由序列特征预测指定头（`speechMask` 或 `musicMask`）的复数频域掩码，返回 `(bins, frames)`。"""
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
            # GLU 把 4*width 压成 2*width，再按复数视图还原成频域掩码。
            bands.append(
                torch.view_as_complex(
                    F.glu(logits, dim=-1).reshape(-1, width, 2).contiguous()
                )
            )
        mask = torch.cat(bands, dim=1)
        bins = w["freqBandBins"]
        # 超出该 band 有效 bin 数的位置用 0 权重屏蔽掉。
        valid = torch.arange(bins.shape[1]) < w["freqCounts"][:, None]
        return (
            (mask[:, bins.clamp_max(mask.shape[1] - 1)] * w["freqBandWeights"] * valid)
            .sum(-1)
            .T
        )

    @torch.inference_mode()
    def separate(self, audio):
        """对一段 16 kHz 上下文音频用原生 48 kHz 模型做双头分离，返回形状 `(2, len(audio))` 的数组。"""
        return np.stack(self._separate_heads(audio, ("speechMask", "musicMask")))

    @torch.inference_mode()
    def music_only(self, audio):
        """Use the same shared model, but do not synthesize a discarded dialogue stem."""
        return self._separate_heads(audio, ("musicMask",))[0]

    def _separate_heads(self, audio, heads):
        # 模型原生采样率是 48 kHz，先上采样 3 倍，算完再降回来。
        wave = torch.from_numpy(resample_poly(audio, 3, 1).astype(np.float32))
        spectrum = torch.stft(wave, 2048, 512, window=self.window, return_complex=True)
        state = self._features(spectrum / self.scale)
        result = []
        for head in heads:
            signal = torch.istft(
                spectrum * self._mask(state, head),
                2048,
                512,
                window=self.window,
                length=len(wave),
            )
            # 降采样后长度可能差一两个点，裁到原长保证对齐。
            result.append(resample_poly(signal.numpy(), 1, 3)[: len(audio)])
        return result
