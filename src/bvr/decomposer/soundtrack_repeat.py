"""把修复后的对话从 song 里删掉之前，先确认里面还剩一份可核验的副本喵。"""

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..audio import normalize_level
from .audio_ops import _embed_engine_bounded
from .music_first_activity import _fit_music_stems
from .soundtrack_copy import supported_copy
from .sung_evidence import correlation, scores


def _shared_bins(lane, residual_voice, prior):
    """在 STFT 域提取 `lane` 中与 `prior` 相位相干、且被 `residual_voice` 支持的部分。"""
    spectrum = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    a, b, c = map(spectrum, (lane, residual_voice, prior))
    # 3 帧 x 5 bin 的均值平滑，用来估计局部功率与互相关。
    mean = lambda z: uniform_filter(z.astype("float64"), size=(3, 5), mode="nearest")
    ab = np.clip(
        mean((a * b.conj()).real) / np.maximum(1.0e-12, mean(abs(a) ** 2)), 0, 1
    )
    # 同时唱出的另一个词可能谐波相同，但相邻帧的相位关系不会保持一致。
    rel = a * c.conj()
    coherent = np.hypot(mean(rel.real), mean(rel.imag)) / np.sqrt(
        np.maximum(1.0e-16, mean(abs(a) ** 2) * mean(abs(c) ** 2))
    )
    signal = istft(
        a * ab * np.clip((coherent - 0.30) / 0.45, 0, 1), nperseg=512, noverlap=384
    )[1][: len(lane)].astype("float32")
    signal[prior == 0] = 0
    return signal


def remaining_words(engine, mix, voice, prior, cues, owner, lo, hi):
    """在 `[lo, hi]` 区间内检查 song 里是否还残留 `owner` 的重复词，返回可扣除的波形或 `None`。"""
    rate = engine.sample_rate
    refs = [c for c in cues if c.owner == owner and (c.hi <= lo or c.lo >= hi)]
    rivals = [c.vector for c in cues if c.owner != owner and (c.hi <= lo or c.lo >= hi)]
    # 不够两段干净参考，或任意分离/提取器缺席，就没法交叉验证。
    if (
        len(refs) < 2
        or engine._blind_separator is None
        or engine._pair_separator is None
        or engine._wideband is None
        or engine._music is None
    ):
        return None
    left = voice - prior
    norm = np.linalg.norm
    # 残余必须够小又够像语音：至少 10% 的人声能量，prior 本身占 48% 以上，语音分 >= 0.85。
    if (
        norm(left) < 0.10 * norm(voice)
        or norm(prior) < 0.48 * norm(voice)
        or scores(engine, left)["speech"] < 0.85
    ):
        return None
    pair = engine._pair_separator.separate(left)
    if pair is None or len(pair) != 2:
        return None
    vec = [
        _embed_engine_bounded(engine, normalize_level(lane), rate) for lane in pair
    ]
    found = []
    for j in range(2):
        a, b = vec[j], vec[1 - j]
        competing = max((float(c @ a) for c in rivals), default=-1)
        # 需要两段互相独立的语句都更偏向这个来源，而不是对手声道或别的说话人。
        # 再把两段向量取平均，降低单段摘录带来的偏差。
        matches = [
            c
            for c in refs
            if c.vector @ (a - b) > 0.10
            and c.vector @ a > competing + engine.config.extraction_consistency_margin
        ]
        verified = any(
            (c.hi <= d.lo or d.hi <= c.lo)
            and (c.vector + d.vector) @ a / 2
            >= engine.config.music_first_speaker_similarity
            for m, c in enumerate(matches)
            for d in matches[m + 1 :]
        )
        if verified and scores(engine, pair[j])["speech"] > 0.85:
            found.append(j)
    if len(found) != 1:
        return None
    j = found[0]
    target, other = pair[j], pair[1 - j]
    for model in (engine._wideband, engine._blind_separator):
        outs = model.separate(left)
        if outs is None:
            return None
        similar = max(outs, key=lambda z: correlation(z, target))
        score = correlation(similar, target)
        if score < 0.70 or score - abs(correlation(similar, other)) < 0.26:
            return None
    actual = mix - prior
    fitted = _fit_music_stems(actual, *engine._music.separate(actual, rate))
    if fitted is None:
        return None
    delta = _shared_bins(target, fitted[0], prior)
    if norm(delta) < 0.12 * norm(left) or norm(left - delta) >= 0.96 * norm(left):
        return None
    # 第一次相减故意只减独立的 vocal 估计；剩下的副本只在原始 mix 也能印证时才回收。
    tail = supported_copy(target - delta, left - delta, actual - delta, prior, other)
    if norm(left - delta - tail) < 0.97 * norm(left - delta):
        delta += tail
    return delta
