"""只精修已有、且各自独立匹配上的 image；绝不从 mask 里倒推说话人喵。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from .residual_witness import aligned_observations, corroborated
from .shift_consensus import separation_views
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges

# 这条来源标记表示 candidate 是 consensus spectrum 融合出来的喵。
ORIGIN = "sepformer:consensus_spectrum"


def consensus_spectrum(x, estimates):
    """对多份估计的频谱取复数中位数，再把和原 mix 的残差按权重分回去喵。

    实部、虚部分别取中位数以保留相位；权重来自各估计的相对功率中位数。
    """
    # 单独一次 shift 可能在本来安静的频点里漏进另一个声音。所以实部虚部分开取
    # 中位数保住相位，然后只把剩下的 mixture 误差按权重分给各个 source 喵。
    def spec(z):
        """做一次 512 点、hop 128 的 STFT，只返回复数频谱。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    spectra = spec(np.stack(estimates))
    # 加 1e-16 防止全零频点除零；权重取各估计相对功率的中位数再归一化。
    power = abs(spectra) ** 2 + 1e-16
    weights = np.median(power / power.sum(axis=1, keepdims=True), axis=0)
    weights /= weights.sum(axis=0)
    # 中位数频谱加上按权重分摊的残余误差，这才是「和原 mix 一致」的融合结果喵。
    center = np.median(spectra.real, axis=0) + 1j * np.median(spectra.imag, axis=0)
    center += weights * (spec(x) - center.sum(axis=0))
    return istft(center, nperseg=512, noverlap=384)[1][..., : len(x)].astype("float32")


def refine_phrase(engine, x, parts, disputed):
    """只对 disputed 里的那条 track 用 consensus 结果重算，其余原样保留喵。

    parts 必须正好 3 条、disputed 非空，而且融合后已知身份不能变、还要通过
    `corroborated` 的独立佐证，否则返回 None。
    """
    if len(parts) != 3 or not disputed:
        return None
    rate = engine.sample_rate
    prior = np.stack([c.audio for c in parts])
    # 每个 separation view 都先用 project_speech 投到语音子空间，再堆成一组观察。
    views = [
        np.stack(project_speech(x, list(v), rate)) for v in separation_views(engine, x)
    ]
    aligned = aligned_observations(prior, views, rate)
    if aligned is None:
        return None
    new = []
    for i, (old, z) in enumerate(
        zip(parts, consensus_spectrum(x, [prior, *aligned]), strict=True)
    ):
        # 没被标记争议的 track 直接沿用旧的，一个字都不动喵。
        if i not in disputed:
            new.append(old)
            continue
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
        new.append(replace(c, origins=(*old.origins, ORIGIN)))
    engine._assign_known_identities([new[i] for i in disputed])
    # 融合后身份变掉、或者出现歧义，就说明改坏了，整份提案都不要喵。
    if any(
        c.identity_ambiguous or c.speaker_id != old.speaker_id
        for c, old in zip(new, parts, strict=True)
    ):
        return None
    # 最后再要求独立 view 能佐证新的三条音频，过不了也返回 None。
    return (
        new if corroborated(x, np.stack([c.audio for c in new]), views, rate) else None
    )
