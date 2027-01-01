"""在分配说话人之前从混音中分出持续的宽带背景。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import istft, stft

from ..enhance import GtcrnDenoiser
from ..errors import BvrError
from ..models import ensure_models
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .speech_projection import project_speech
from .types import _SpeechCandidate

ORIGIN = "gtcrn:background_reduction"
_RATE = 16000
_FRAME = 512
_OVERLAP = 384
_BLOCK = 8 * _RATE
_FADE = _RATE // 4


def _spectrum(x: np.ndarray) -> np.ndarray:
    return stft(x, nperseg=_FRAME, noverlap=_OVERLAP)[2]


def _noise_floor(power: np.ndarray) -> np.ndarray | None:
    """从每个频点的安静帧估计噪声功率。要求底噪够响、持续且分布在多个频带。"""
    total = float(power.mean(axis=1).sum())
    if total <= 1e-12:
        return None
    low, typical = np.quantile(power, (0.10, 0.50), axis=1)
    # 近静音、语音间歇和短暂冲击不能单独触发降噪。
    if low.sum() < 0.003 * total:
        return None
    # 排除窄带音调，以及多个说话人轮番填满时域但各频带仍有明显起伏的情况。
    audible = typical > total * 1e-7
    steady = audible & (low >= 0.06 * typical)
    if steady.sum() < max(24, 0.45 * audible.sum()):
        return None
    # 平稳高斯噪声的单频点功率近似指数分布，以其第十百分位反推均值。
    return (low / -np.log(0.9)).astype(np.float32)


def _load_denoiser(engine: _DecomposerContext) -> GtcrnDenoiser:
    existing = engine._background_denoiser
    if existing is None:
        models = ensure_models(
            engine.models.campplus.parent,
            include_denoiser=True,
            include_semantic=False,
            download=engine.config.auto_download,
        )
        assert models.gtcrn is not None
        existing = GtcrnDenoiser(models.gtcrn, engine._engine_config)
        engine._background_denoiser = existing
    return existing


def _reduce_block(engine: _DecomposerContext, x: np.ndarray) -> np.ndarray | None:
    spectrum = _spectrum(x)
    power = np.abs(spectrum) ** 2
    floor = _noise_floor(power)
    if floor is None:
        return None
    # 镜像预热，尾部额外补帧。GTCRN 会截掉不足一帧的部分，只截取原始时间格。
    denoiser = _load_denoiser(engine)
    lead = _RATE // 2
    padded = np.pad(x, (lead, 2 * _FRAME), mode="reflect")
    speech = denoiser.denoise(padded, _RATE)[lead : lead + len(x)]
    if speech.shape != x.shape or not np.isfinite(speech).all():
        return None
    if not engine._segmenter.segments(speech, _RATE):
        return None

    # 只取增强模型的软掩码，保留原相位。强语音频点有底噪估计给出的衰减上限，
    # 即使模型倾向只保留主讲人，也不能把高出噪声很多的另一人直接送去背景。
    estimate = _spectrum(speech)
    voice = np.abs(estimate) ** 2
    noise = np.abs(spectrum - estimate) ** 2
    mask = np.sqrt(voice / np.maximum(voice + noise, 1e-20))
    # 把偶然的噪声尖峰限幅，在约 24 ms × 22 Hz 的邻域里检查持续的弱语音。
    # 平均功率高于当地噪声底时，至少留下扣除保守噪声估计后的那部分功率。
    relative = np.minimum(power / np.maximum(floor[:, None], 1e-20), 30)
    local = gaussian_filter(relative, sigma=(0.7, 3))
    protection = np.sqrt(np.maximum(0, 1 - 1.75 / np.maximum(local, 1e-12)))
    spectrum *= np.maximum(mask, protection)
    result = istft(spectrum, nperseg=_FRAME, noverlap=_OVERLAP)[1][: len(x)]
    # 只在减掉了可测的背景且没有移除大部分原始能量时启用。
    # 粗糙的噪声掩码自身会带有语音调制，不能仅靠残差 VAD 判定漏人。
    removed = x - result
    ratio = np.linalg.norm(removed) / np.linalg.norm(x)
    if not 0.08 <= ratio <= 0.80:
        return None
    return result


def reduce_background(
    engine: _DecomposerContext, mixture_scaled: np.ndarray
) -> np.ndarray | None:
    """返回与输入同长同电平基准的人声总线。无可靠底噪或可选模型不可用时返回 None。"""
    n = len(mixture_scaled)
    if (
        engine.sample_rate != _RATE
        or n < _RATE
        or engine.config.single not in ("all", "speech")
        or getattr(engine, "models", None) is None
    ):
        return None
    # 均分以免最后一块过短。相邻块的修改量按互补的余弦窗叠加，未处理区域保持原样。
    count = (n + _BLOCK - 1) // _BLOCK
    ramp = np.sin(np.linspace(0, np.pi / 2, 2 * _FADE, dtype=np.float32)) ** 2
    output = None
    for i in range(count):
        start = max(0, i * n // count - _FADE)
        stop = min(n, (i + 1) * n // count + _FADE)
        block = mixture_scaled[start:stop]
        try:
            cleaned = _reduce_block(engine, block)
        except (BvrError, OSError, RuntimeError, ValueError):
            # 下载、加载或推理失败都不改变本次分轨的输入。
            return None
        if cleaned is None:
            continue
        delta = cleaned - block
        if start:
            delta[: len(ramp)] *= ramp
        if stop < n:
            delta[-len(ramp) :] *= 1 - ramp
        if output is None:
            output = mixture_scaled.copy()
        output[start:stop] += delta
    return output


def refine_noisy_stems(
    engine: _DecomposerContext, cleaned: np.ndarray, tracks: list[_SpeechCandidate]
) -> bool:
    """把降噪结果投影到已分开的短对白，只在有轨道支持的区域补偿频谱。"""
    if (
        not 2 <= len(tracks) <= 3
        or len(cleaned) > _BLOCK
        or any(c.speaker_id or c.identity_ambiguous for c in tracks)
    ):
        return False
    guides = [c.audio for c in tracks]
    total = np.linalg.norm(cleaned)
    # 对不完整的分离不能强制回混，否则会把漏掉的人分摊给其他人。
    if total < 1e-7 or np.linalg.norm(cleaned - sum(guides)) > 0.50 * total:
        return False
    images = project_speech(cleaned, guides, engine.sample_rate)
    changes = []
    for track, image in zip(tracks, images, strict=True):
        delta = _fade_regions(
            image - track.audio,
            engine.sample_rate,
            [(a, b) for a, b, _ in track.clips],
            fade_ms=engine.config.fade_ms,
        )
        if np.linalg.norm(delta) > 0.5 * np.linalg.norm(track.audio):
            return False
        changes.append(delta)
    # 留下部分独立分离估计，降低投影分摊串音的风险。所有轨通过才一起更新。
    for track, delta in zip(tracks, changes, strict=True):
        track.audio = track.audio + (2 / 3) * delta
    return True
