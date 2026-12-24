"""在把混合的第二轨分开时，保持已核验的那位说话人原样不动喵。"""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..audio import normalize_level
from ..errors import BvrError
from .context import _DecomposerContext
from .recursive_four import _narrow, affinity
from .sung_evidence import consistent_role
from .turn_export import eligible, render_turns, verified_export
from .turn_observation import follow_cues, observed_turns, solo_masks
from .types import _SpeechCandidate


def _guide_activity(engine, mix, old):
    """确认混音里反复出现三个槽位、一个引导者只占一个槽位，返回选中下标和活跃曲线喵。"""
    rate = engine.sample_rate
    signals = [normalize_level(x) for x in (mix, *(c.audio for c in old))]
    chosen = None
    votes = []
    # 在 0、0.8、1.5 秒三个偏移各看一次，三次结论必须一致
    for offset in (0, round(0.8 * rate), round(1.5 * rate)):
        reading = engine._diarizer.local_activity(signals, offset)
        if reading is None:
            return None
        labels, centers, hop = reading
        times = np.sort(labels.sum(1) * hop, axis=1)
        # 混音要有至少三个槽位，且第三个槽位累计时长 >=0.6 秒
        if times.shape[1] < 3 or times[0, -3] < 0.6:
            return None
        # 引导者要求主槽位 >=1.2 秒、次槽位 <=0.10 秒，且只能有一位符合
        singles = np.flatnonzero((times[1:, -1] >= 1.2) & (times[1:, -2] <= 0.10))
        if len(singles) != 1:
            return None
        index = int(singles[0])
        mixed = 1 - index
        other = labels[1 + mixed]
        # 三次选中的引导者必须是同一个，混合轨的重叠时长也要 >=0.32 秒
        if (chosen is not None and index != chosen) or (
            other.sum(1) >= 2
        ).sum() * hop < 0.32:
            return None
        chosen = index
        votes.append(
            np.interp(
                np.arange(len(mix)), centers, labels[1 + index].sum(1), left=0, right=0
            )
            > 0.5
        )
    return chosen, np.mean(votes, axis=0)


def _images(engine, mix, kept, remaining, support):
    """用多种分离器在残差上重建两路图像并做一致性核验，返回两路波形或 None 喵。"""
    rate = engine.sample_rate
    # 5 阶 3.3 kHz 低通，只看低频段做图像归属比对
    sos = butter(5, 3300, fs=rate, output="sos")

    def low(x):
        """对信号做零相位低通滤波并转成 float32 喵。"""
        return sosfiltfilt(sos, x).astype("float32")

    full = _narrow(engine._blind_separator, mix)
    if full is None:
        return None
    c = affinity(low(kept[None]), low(full))[0]
    j = int(c.argmax())
    # 已核验引导者必须对应其中一路（>=0.955），与其他路几乎无关（<=0.16）
    if c[j] < 0.955 or np.max(abs(np.delete(c, j))) > 0.16:
        return None
    anchors = solo_masks(support)
    first = follow_cues(remaining, np.delete(full, j, axis=0), anchors, rate)
    if first is None:
        return None
    rows = [first]
    # 再换三种分离器各拆一遍，全部要跟得上同一组 cue
    for separate in (
        engine._pair_separator.separate,
        lambda x: _narrow(engine._blind_separator, x),
        engine._wideband.separate,
    ):
        raw = separate(remaining)
        part = follow_cues(remaining, raw, anchors, rate) if raw is not None else None
        if part is None:
            return None
        rows.append(part)
    # 独立识别出的源在同时说话的词上也必须一致，而不只是在单声道独占时一致
    both = (support > 0.5).all(0)
    # 两路同时活跃的时长不足 0.32 秒，样本太少无法比较
    if both.sum() < 0.32 * rate:
        return None
    narrow = low(rows[0])[:, both]
    for witness in rows[1:]:
        c = affinity(narrow, low(witness)[:, both])
        own = np.diag(c)
        # 自身亲和度 >=0.70，且领先对手 >=0.28 才算一致
        if min(own) < 0.70 or min(own - abs(c[[0, 1], [1, 0]])) < 0.28:
            return None
    # 取多路结果的中位数，压掉个别分离器的离群值
    return np.median(rows, axis=0)


def split_mixed_turn(
    engine: _DecomposerContext, mix: np.ndarray, old: list[_SpeechCandidate]
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """把两位说话人混在一起的一轮拆开，返回新的候选列表和活跃矩阵；不适用就返回 None 喵。"""
    # 只在已有两路、允许三说话人、且满足导出条件时尝试
    if (
        len(old) != 2
        or engine.config.max_speakers < 3
        or not eligible(engine, mix, old)
    ):
        return None
    try:
        decision = _guide_activity(engine, mix, old)
        if decision is None or not consistent_role(engine, mix, "speech"):
            return None
        k, kept_activity = decision
        keep = old[k]
        remaining = mix - keep.audio
        support = observed_turns(engine, remaining, 2)
        if support is None or len(support) != 2:
            return None
        images = _images(engine, mix, keep.audio, remaining, support)
        if images is None:
            return None
        parts = render_turns(engine, images)
        if parts is None:
            return None
        # 最终还要走一遍导出校验，把引导者活跃度和新拆出的支持度拼在一起
        return verified_export(
            engine, mix, old, [keep, *parts], np.vstack([kept_activity, support])
        )
    except (BvrError, OSError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None
