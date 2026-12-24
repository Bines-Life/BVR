"""检查清理对白通道之后，之前已经归属好的声音是否都还保得住喵。"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .context import _DecomposerContext
from .guide_coverage import accounted_speech, coverage
from .independent_speech import ORIGIN
from .music_first_turns import _signal_residual_ratio
from .sung_evidence import correlation, scores
from .types import _MusicFirstState, _SpeechCandidate


def preserves_guides(
    engine: _DecomposerContext,
    guides: list[_SpeechCandidate],
    candidates: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
) -> bool:
    """逐条 guide、逐个约 2 秒小块检查旧语音能否被新 candidate 加伴奏解释喵。

    只要有一块的重建误差超过该块能量的 42%，或者本该是对白的内容在新 speech stem
    上找不到、又被语义判为明显的 speech，就返回 False。
    """
    rate = engine.sample_rate
    for guide in guides:
        for start, end, _ in guide.clips:
            # 大约每 2 秒切一刀，切出采样点边界；不足 0.2 秒的小块下面会跳过喵。
            cuts = (
                np.linspace(
                    round(start * rate),
                    min(len(vocals), round(end * rate)),
                    max(1, round((end - start) / 2)) + 1,
                )
                .round()
                .astype(int)
            )
            for lo, hi in pairwise(cuts):
                # 太短的小块统计不稳，直接跳过。
                if hi - lo < 0.20 * rate:
                    continue
                sl = slice(lo, hi)
                old = guide.audio[sl]
                energy = float(old @ old)
                if energy <= 1e-9:
                    continue
                # 用所有新 candidate 加 vocals、music 当基，最小二乘拟合旧片段喵。
                basis = np.column_stack(
                    [*(c.audio[sl] for c in candidates), vocals[sl], music[sl]]
                )
                coeff = np.linalg.lstsq(basis, old, rcond=None)[0]
                error = old - basis @ coeff
                # 重建误差超过能量的 42% 就说明旧内容没被保住。
                if error @ error > 0.42 * energy:
                    return False
                # 明确的对白不能靠「把它扔给 music bus」来解释，还得真的出现在某条新 speech stem 上喵。
                if max(correlation(c.audio[sl], old) for c in candidates) < 0.42:
                    s = scores(engine, old)
                    # 语义上很像 speech、又不像 singing 的片段，找不到就否决。
                    if s["speech"] >= 0.72 and s["singing"] < 0.25:
                        return False
    return True


def all_guides_retained(
    guides: list[_SpeechCandidate],
    candidates: list[_SpeechCandidate],
    vocals: np.ndarray,
    rate: int,
) -> bool:
    """检查是否每条 guide 都能和唯一一条 candidate 一一对上、且逐段高度相关喵。

    要求 guide 和 candidate 数量一致；每条 guide 最佳匹配的相关度至少 0.65、
    还要明显压过第二候选；每个 1.5 秒小块上新 candidate 相关至少 0.45，
    并且旧片段本身不太像 vocals，免得把没动过的东西当成保住了。
    """
    if not guides or len(guides) != len(candidates):
        return False
    claimed = set()
    for g in guides:
        affinity = np.array([correlation(g.audio, c.audio) for c in candidates])
        j = int(np.argmax(affinity))
        # 最佳候选被占了、相关不够、或者和亚军拉不开 0.18 的差距，都不算一一对应喵。
        if (
            j in claimed
            or affinity[j] < 0.65
            or (len(affinity) > 1 and np.sort(affinity)[-2] > affinity[j] - 0.18)
        ):
            return False
        claimed.add(j)
        for a, b, _ in g.clips:
            # 每个 clip 按 1.5 秒一段切小块来局部比对。
            cuts = (
                np.linspace(
                    round(a * rate), round(b * rate), max(1, round((b - a) / 1.5)) + 1
                )
                .round()
                .astype(int)
            )
            for lo, hi in pairwise(cuts):
                old = g.audio[lo:hi]
                new = candidates[j].audio[lo:hi]
                # 太短或太安静的块直接跳过，统计上没有意义。
                if len(old) < 0.18 * rate or np.linalg.norm(old) < 1e-6:
                    continue
                # 新 candidate 必须和旧片段足够像；旧片段如果明显带着 vocals，
                # 说明它本来就没归属清楚，也不算保留成功喵。
                if (
                    correlation(old, new) < 0.45
                    or abs(correlation(old, vocals[lo:hi])) > 0.38
                ):
                    return False
    return True


def uncertain_song_intervals(
    state: _MusicFirstState,
    guides: list[_SpeechCandidate],
    candidates: list[_SpeechCandidate],
    dialogue: np.ndarray,
    vocals: np.ndarray,
    music: np.ndarray,
    active: tuple[tuple[float, float], ...],
    rate: int,
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]] | None:
    """保留旧的 singing 区间，只在有证据的地方修正这些区间里的音频喵。

    返回 `(known, unclassified)`：前者是之前已确认的 singing 区间，后者是从当前活动区间
    里扣掉 known 之后剩下的部分；证据不足时返回 None。
    """
    known = state.vocal_music_intervals
    if not guides and not known:
        return None
    # 有新 candidate 是独立提取出来的，才敢动旧的 singing 区间喵。
    independent = any(ORIGIN in c.origins for c in candidates)
    if known and not (
        independent
        and coverage(
            state.vocals_scaled, candidates, vocals, music, known, rate, old_song=True
        )
    ):
        return None
    if all_guides_retained(guides, candidates, vocals, rate):
        # 每个声音只有一条旧 track 时，要求能证明旧音频里确实少了 speech 能量。
        old = sum((g.audio for g in guides), start=np.zeros_like(dialogue))
        if _signal_residual_ratio(dialogue, old) < 0.30:
            return None
    elif not (
        independent
        and len(candidates) >= len(guides)
        and accounted_speech(guides, candidates, vocals, music, rate)
    ):
        # 混合片段的切片加起来可能完美吻合，但两个说话人都认错了，所以不能只看总和喵。
        return None
    # 从当前活动区间里，把每个已知 singing 区间覆盖的部分扣掉，得到 unclassified。
    unclassified = active
    for a, b in known:
        unclassified = tuple(
            (lo, hi)
            for s, e in unclassified
            for lo, hi in ((s, min(a, e)), (max(b, s), e))
            if hi > lo
        )
    return known, unclassified
