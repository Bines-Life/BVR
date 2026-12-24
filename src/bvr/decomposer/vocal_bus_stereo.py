"""用真实的左右声道观测，细化已经验证过的对白结果喵。"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np
from scipy.signal import istft, stft

from .activity_evidence import confirms_activity
from .context import _DecomposerContext
from .shift_consensus import disputed_tiles, separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role
from .types import _SpeechCandidate
from .vocal_bus_edges import supported_edges
from .vocal_bus_evidence import side_explained

# 这一路 refinement 的 origin 标签，用于追溯候选来源
ORIGIN = "sepformer:verified_channel_dialogue"


def _observe(
    engine: _DecomposerContext, channel: np.ndarray, prior: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """在单个声道上枚举分离视图和 speaker 排列，返回匹配的镜像与增益，否则 ``None``。

    匹配要求对角线相关够高、非对角线互相关很低、增益落在合理区间且无争议 tile 喵。
    """
    rate = engine.sample_rate
    for v in stable_groups(
        separation_views(engine, channel), channel, len(prior), rate
    ):
        images = np.stack(project_speech(channel, list(v), rate))
        power = (prior * prior).sum(1)
        dot = prior @ images.T
        # 归一化互相关矩阵，每行是一个 prior 与各张 image 的相似度
        aff = dot / np.maximum(
            1e-12, np.sqrt(power[:, None]) * np.linalg.norm(images, axis=1)
        )
        for order in permutations(range(len(prior))):
            match = aff[:, list(order)]
            # 对角必须够像（>=0.92），非对角互串必须够低（<=0.20），否则换下一个排列
            if (
                np.min(np.diag(match)) < 0.92
                or np.max(np.abs(match[~np.eye(len(prior), dtype=bool)])) > 0.20
            ):
                continue
            z = images[list(order)]
            # 投影增益必须落在 [0.12, 2.1]，且重映射后不能出现争议 tile
            g = np.diag(dot[:, list(order)]) / np.maximum(power, 1e-12)
            if not (0.12 <= g.min() and g.max() <= 2.1) or np.any(
                disputed_tiles(prior * g[:, None], z, rate)
            ):
                continue
            return z, g
    return None


def channel_estimate(
    dry: np.ndarray, side: np.ndarray, images: np.ndarray, gains: np.ndarray, rate: int
) -> np.ndarray:
    """把左右两个观测融合成每人一条 mono 镜像，并给出重建的声道估计。

    耳朵里更响的那一路权重更大，最后还原出与 ``dry`` 等长相加和喵。
    """
    # 把两个观测拟合成每人一条 mono 镜像，偏响的那只耳朵给更大权重，
    # 再恢复精确的 dry 加和关系。
    g = gains / gains.mean(0)
    pan = ((g[0] - g[1]) / 2)[:, None, None]
    joined = (g[:, :, None] * images).sum(0) / np.sum(g * g, axis=0)[:, None]
    stems = project_speech(dry, list(joined), rate)

    def spec(x):
        """对一组信号做 STFT，只返回 ``nperseg=512``、hop 256 的复频谱。"""
        return stft(x, nperseg=512, noverlap=384)[2]

    z = spec(np.stack(stems))
    # 每个时频 bin 按能量占比加权，得到该 bin 的声像位置与其方差
    power = abs(z) ** 2 + 1e-16
    weights = power / power.sum(0)
    mean = (weights * pan).sum(0)
    var = (weights * (pan - mean) ** 2).sum(0)
    # 把 side 当作第二观测来约束。pan 因子先中心化，保证修正量之和为零；
    # 正则项限制只有单一 source 或声像重合的 bin 上的放大。
    remainder = spec(side) - (z * pan).sum(0)
    z += weights * (pan - mean) * remainder / (0.2**2 + var)
    return istft(z, nperseg=512, noverlap=384)[1][..., : len(dry)].astype("float32")


def stereo_images(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    side: np.ndarray,
    parts: list[_SpeechCandidate],
) -> list[_SpeechCandidate] | None:
    """用 ``mix``/``dry``/``side`` 重建 2～3 人的双声道对白候选。

    ``side`` 已被原始候选解释时原样返回；任何一致性或活动性检查失败都返回 ``None`` 喵。
    """
    rate = engine.sample_rate
    if side_explained(side, parts, mix, rate):
        return parts
    # 只处理 2～3 人的情况，人数更多时这套左右声道拟合不够稳
    if len(parts) not in (2, 3):
        return None
    prior = np.stack([c.audio for c in parts])
    p = np.linalg.lstsq(prior.T, side, rcond=None)[0]
    # side 中残差过大，说明现有 parts 根本拟合不出 side，放弃
    if np.linalg.norm(side - prior.T @ p) > 0.40 * np.linalg.norm(side):
        return None
    ears = []
    gains = []
    # 分别构造左、右两只耳朵的观测：dry + side 和 dry - side
    for sign in (1, -1):
        found = _observe(engine, dry + sign * side, prior)
        if found is None:
            return None
        z, g = found
        # 观测得到的增益必须和线性拟合的 1 ± p 对得上
        if np.max(abs(g - (1 + sign * p))) > 0.20:
            return None
        ears.append(z)
        gains.append(g)
    gs = np.stack(gains)
    # 两只耳朵的增益之和理论上应等于 2，偏离超过 0.20 说明拟合不可靠
    if np.max(abs(gs.sum(0) - 2)) > 0.20:
        return None
    new = []
    images = np.stack(ears)
    estimates = channel_estimate(dry, side, images, gs, rate)
    pan = (gs[0] - gs[1]) / gs.sum(0)
    # 估计结果解释不掉的 side 部分，后面交给 supported_edges 判断边界
    unexplained = side - pan @ estimates
    for i, (old, z) in enumerate(zip(parts, estimates, strict=True)):
        if not consistent_role(engine, z, "speech"):
            return None
        c = engine._analyze_candidate(z, ORIGIN)
        if c is None:
            return None
        c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
        c = supported_edges(
            c,
            z,
            images[:, i],
            gs[:, i],
            unexplained + pan[i] * z,
            pan[i],
            rate,
            engine.config.fade_ms,
        )
        new.append(replace(c, origins=(*old.origins, ORIGIN)))
    engine._assign_known_identities(new)
    # 重建之后身份必须仍然清楚，而且不能从原来的说话人漂走
    if any(
        c.identity_ambiguous or c.speaker_id != old.speaker_id
        for c, old in zip(new, parts, strict=True)
    ):
        return None
    signals = [c.audio for c in new]
    if not side_explained(side, new, mix, rate) or not all(
        confirms_activity(engine, z, signals, new) for z in (dry, mix)
    ):
        return None
    # 融合和 VAD 处理完之后，再拿最终导出结果对每只耳朵复核一遍。
    for ear, g in zip(ears, gains, strict=True):
        a = np.stack(signals) * g[:, None]
        if np.any(disputed_tiles(a, ear, rate)):
            return None
    return new
