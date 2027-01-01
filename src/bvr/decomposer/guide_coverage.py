"""检验已分给 guide 的音频到底能不能由某个物理源解释得通喵。

按短语切块做有界非负最小二乘，看人声源、歌声、音乐三部分合起来能不能
还原这段旧波形，以及能量占比是否符合旧标签的预期。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import pairwise

import numpy as np

from .types import _SpeechCandidate


def preserves_speech(
    before: np.ndarray,
    after: np.ndarray,
    rate: int,
    *,
    relative_floor: float = 1e-4,
    original: np.ndarray | None = None,
    all_offsets: bool = False,
) -> bool:
    """校验原轨短音的时刻、轨道和波形。分频检查时 original 提供原轨全频功率。"""
    signals = (before, after) if original is None else (before, after, original)
    if not 0 <= relative_floor < 1 or any(
        not isinstance(a, np.ndarray)
        or np.ma.isMaskedArray(a)
        or a.ndim != 1
        or a.shape != before.shape
        or a.dtype.kind != "f"
        or not np.isfinite(a).all()
        for a in signals
    ):
        return False
    if round(rate * 0.01) < 1 or round(rate * 0.08) > len(before):
        return False
    for _, energy, margin, reference in projection_windows(
        before, after, rate, original, all_offsets=all_offsets
    ):
        # 默认保护低至该轨峰值功率以下 40 dB 的语音。任何一个活跃窗
        # 里原声同向分量衰减超过一半，就保留原先的整组轨道。
        # 分频时以相同窗长的全频峰功率作参考，带内可以没有活跃窗，
        # 但全频轨不能全静音。这样不会把带限录音中的底噪当成短音。
        floor = relative_floor * reference.max()
        if not np.any(reference > floor) or not np.all(margin[energy > floor] >= 0):
            return False
    return True


def projection_windows(
    before: np.ndarray,
    after: np.ndarray,
    rate: int,
    original: np.ndarray | None,
    *,
    all_offsets: bool,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """给出窗宽、能量、半幅余量和原半窗步进下的参考能量。"""
    # 前缀和用于计算原轨功率与新轨在原波形方向上的投影。分别检查
    # 瞬态和音节，窗口重叠一半，最后一窗对齐录音末尾。
    old = before.astype(np.float64)
    # 先逐样本减掉允许的衰减量。恰好减半的一整窗会精确累加零，
    # 避免两个大前缀分别相减后在临界值附近误判。
    terms = [old * old, old * (after - 0.5 * old)]
    if original is not None:
        terms.append(np.square(original, dtype=np.float64))
    values = np.stack(terms)
    sums = np.cumsum(np.pad(values, ((0, 0), (1, 0))), axis=1)
    for seconds in (0.01, 0.08):
        width = round(rate * seconds)
        last = len(old) - width
        starts = np.r_[np.arange(0, last, max(1, width // 2)), last]
        windows = sums[:, starts + width] - sums[:, starts]
        energy, margin = windows[:2]
        reference = energy if original is None else windows[2]
        # 仅对需要逐采样点保护的场景加密。门槛仍以原来各窗长的
        # 半步网格及尾窗定标，不因新发现的更高峰值而漏检原有轻声。
        if all_offsets:
            energy, margin = sums[:2, width:] - sums[:2, :-width]
        yield width, energy, margin, reference


def coverage(
    old: np.ndarray,
    speech: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
    spans: Iterable[tuple[float, float]],
    rate: int,
    *,
    old_song: bool = False,
) -> bool:
    """多条已确认的人声可以共同解释同一段临时 turn 切片喵。

    对每个短语分别拟合，gain 限制在非负且有上界。未分类的音乐 vocal 不能
    顶替已有的说话人声；反过来，修正歌曲标签则要求 speech 和残留的音乐
    vocal 两边都拿得出证据。
    """
    voice_energy = song_energy = total = 0.0
    for start, end in spans:
        # 每约 1.2 秒切一小块，块太短统计不稳，太长又分不清局部成分
        cuts = (
            np.linspace(
                round(start * rate),
                min(len(old), round(end * rate)),
                max(1, round((end - start) / 1.2)) + 1,
            )
            .round()
            .astype(int)
        )
        for lo, hi in pairwise(cuts):
            target = old[lo:hi].astype(float)
            power = float(target @ target)
            # 能量太低或块太短（不足 0.10 秒）就跳过，别让除法爆掉
            if power < 1e-8 or len(target) < 0.10 * rate:
                continue
            sources = np.column_stack(
                [*(c.audio[lo:hi] for c in speech), vocals[lo:hi], music[lo:hi]]
            ).astype(float)
            # gain 截断到 [0, 1.8]，允许略微放大但不许反相或无限放大
            gains = np.clip(np.linalg.lstsq(sources, target, rcond=None)[0], 0.0, 1.8)
            v = sources[:, :-2] @ gains[:-2]
            s = sources[:, -2] * gains[-2]
            error = target - v - s - sources[:, -1] * gains[-1]
            # 人声 + 歌声 + 音乐合起来还解释不了 68% 能量就判不成立
            if error @ error > 0.32 * power:
                return False
            # 旧标签不是歌曲时：不容许歌声能量过大，也不容许人声能量过小
            if not old_song and (s @ s > 0.19 * power or v @ v < 0.40 * power):
                return False
            voice_energy += float(v @ v)
            song_energy += float(s @ s)
            total += power
    if total <= 1e-8:
        return False
    # 旧标签是歌曲时，人声和歌声都得占到一定比例才算两样都成立
    return not old_song or (voice_energy > 0.16 * total and song_energy > 0.015 * total)


def accounted_speech(
    guides: Iterable[_SpeechCandidate],
    tracks: list[_SpeechCandidate],
    vocals: np.ndarray,
    music: np.ndarray,
    rate: int,
) -> bool:
    """检查每条 guide 是否都能被 tracks 中合适的候选解释，全部通过返回 True。

    匿名 guide 可以交给任意 track 解释；已命名的 guide 只允许同名的唯一
    一条 track 来解释，没有或不止一条都判 False 喵。
    """
    for guide in guides:
        eligible = (
            tracks
            if guide.speaker_id is None
            else [c for c in tracks if c.speaker_id == guide.speaker_id]
        )
        if not eligible or (guide.speaker_id is not None and len(eligible) != 1):
            return False
        if not coverage(
            guide.audio,
            eligible,
            vocals,
            music,
            ((a, b) for a, b, _ in guide.clips),
            rate,
        ):
            return False
    return True
