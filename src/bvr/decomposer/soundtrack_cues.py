"""拿一段不相交的已说对白当 prompt，绝不从有争议的音频里注册声纹喵。这是音色参考的唯一合法来源。"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from ..timeline import merge_intervals
from .audio_ops import _embed_engine_bounded
from .context import _DecomposerContext
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores
from .types import _SpeechCandidate


@dataclass(frozen=True)
class Cue:
    """一条独立的说话人音色参考，绑定某个轨道里一段已确认的独说音频喵。"""

    owner: int  # 所属候选轨道的下标
    lo: int  # 参考片段起点，单位采样
    hi: int  # 参考片段终点，单位采样
    prompt: np.ndarray  # 循环铺到约 3.2 秒、做过电平归一化的 prompt 波形
    vector: np.ndarray  # 原始参考片段的说话人 embedding


def anchored_cues(group, speaker, cues, rate):
    """只保留真正被该说话人独立 cue 嵌入覆盖到的参考，返回过滤后的 cue 列表喵。"""
    return [
        c
        for c in cues
        if sum(
            overlap(c.lo / rate, min(c.hi / rate, c.lo / rate + 5), z.start, z.end)
            for z in group
            if z.speaker == speaker
        )
        >= 0.5 * min(5, (c.hi - c.lo) / rate)
    ]


def spoken_cues(
    engine: _DecomposerContext, tracks: list[_SpeechCandidate]
) -> list[Cue]:
    """从各轨道里挑出干净、够长、非演唱的独说片段，构建 cue 列表；每条轨道最多 4 条喵。"""
    rate = engine.sample_rate
    result = []
    for i, track in enumerate(tracks):
        # 按 clip 长度从长到短排，优先用最长最稳的片段当参考。
        for start, end, _ in sorted(track.clips, key=lambda c: c[0] - c[1]):
            if end - start < 0.8:
                continue
            lo, hi = round(start * rate), round(end * rate)
            # 不用有别人同时说话的重叠段当参考说话人喵。
            target = track.audio[lo:hi]
            if any(
                np.linalg.norm(t.audio[lo:hi]) > 0.21 * np.linalg.norm(target)
                for j, t in enumerate(tracks)
                if j != i
            ):
                continue
            x = track.audio[lo:hi][: 5 * rate]
            if len(x) < 0.8 * rate or np.mean(x * x) < 1e-9:
                continue
            tag = scores(engine, x)
            # 必须是像说话、不像唱歌的片段，才配当 prompt。
            if tag["speech"] < 0.75 or tag["singing"] > 0.20:
                continue
            # 尾部补 70ms 静音再循环平铺到至少 3.2 秒，给提取器足够上下文。
            unit = np.pad(x, (0, round(0.07 * rate)))
            prompt = normalize_level(
                np.tile(unit, max(1, int(np.ceil(3.2 * rate / len(unit)))))
            )
            result.append(
                Cue(
                    i,
                    lo,
                    hi,
                    prompt,
                    _embed_engine_bounded(engine, normalize_level(x), rate),
                )
            )
            if sum(c.owner == i for c in result) >= 4:
                break
    return result


def prompted_part(
    engine: _DecomposerContext,
    mix: np.ndarray,
    voice: np.ndarray,
    cues: list[Cue],
    lo: int,
    hi: int,
) -> tuple[int, np.ndarray] | None:
    """用最相似的 cue 做目标提取，返回 `(owner, 提取出的波形)`，证据不足时返回 `None`喵。"""
    rate = engine.sample_rate
    eligible = [c for c in cues if c.hi <= lo or c.lo >= hi]
    if not eligible or np.mean(voice * voice) < 1e-8 or engine._extractor is None:
        return None
    vector = _embed_engine_bounded(engine, normalize_level(voice), rate)
    ranked = sorted(eligible, key=lambda c: float(vector @ c.vector), reverse=True)
    cue = ranked[0]
    affinity = float(vector @ cue.vector)
    min_match = engine.config.music_first_speaker_similarity
    # 和第二名说话人的相似度比一比，拉开不了差距就不认领。
    rival = max(
        (float(vector @ c.vector) for c in ranked if c.owner != cue.owner), default=-1.0
    )
    if (
        affinity < min_match - 0.12
        or affinity - rival < engine.config.extraction_consistency_margin
    ):
        return None
    views = []
    # 分别从纯人声和完整混合里提取一次，两个结果互相印证才往下走喵。
    for source in (voice, mix):
        padded = np.pad(source, (0, max(0, 4 * rate - len(source))))
        views.append(
            engine._extractor.extract(padded, reference=cue.prompt)[: len(source)]
        )
    if min(correlation(voice, z) for z in views) < 0.24 or correlation(*views) < 0.45:
        return None

    # 在原始人声图像上估计掩码，只保留两次 prompted 提取都支持的能量；
    # 两次提取分别是有伴奏和无伴奏的喵。

    def spec(z):
        """计算短时傅里叶频谱喵。"""
        return stft(z, nperseg=512, noverlap=384)[2]

    v = spec(voice)
    weights = []
    for z in views:
        zf = spec(z)
        # 用提取结果与原始频谱的投影系数当掩码，夹在 [0, 1] 之间。
        weights.append(np.clip((zf * v.conj()).real / (abs(v) ** 2 + 1e-12), 0, 1))
    y = istft(v * np.sqrt(weights[0] * weights[1]), nperseg=512, noverlap=384)[1][
        : len(voice)
    ].astype("float32")
    if (
        np.linalg.norm(y) < 0.16 * np.linalg.norm(voice)
        or scores(engine, y)["speech"] < 0.75
    ):
        return None
    vy = _embed_engine_bounded(engine, normalize_level(y), rate)
    # 提取结果还得回炉验证：不仅要像本方 cue，也不能被别的说话人 cue 追平喵。
    if vy @ cue.vector < min_match or any(
        vy @ c.vector + engine.config.extraction_consistency_margin > vy @ cue.vector
        for c in eligible
        if c.owner != cue.owner
    ):
        return None
    return cue.owner, y


def voice_activity(engine, z):
    """用 VAD 求 `z` 的语音活跃区间，返回合并后的 `(起, 止)` 秒级列表，首尾各留 50ms 余量喵。"""
    r = engine.sample_rate
    pad = round(0.25 * r)
    segments = engine._segmenter.segments(normalize_level(np.pad(z, (pad, pad))), r)
    return merge_intervals(
        [
            (
                max(0, (s.start_sample - pad) / r - 0.05),
                min(len(z) / r, (s.end_sample - pad) / r + 0.05),
            )
            for s in segments
            if s.end_sample > pad and s.start_sample < pad + len(z)
        ]
    )
