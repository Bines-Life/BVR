"""独立于分离器输出顺序，找回那些短促的独白线索喵。

在三个时间偏移下读 diarizer 的活动掩码，按交集一致性对齐并取平均。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..audio import normalize_level


def observed_turns(engine, mix: np.ndarray, minimum: int) -> np.ndarray | None:
    """返回对齐后的说话人活动支持度矩阵（约 `(人数, 采样点)`），失败返回 `None` 喵。

    人数必须落在 `[minimum, min(3, max_speakers)]`，且每位说话人的独白时长要够。
    """
    diarizer, rate = engine._diarizer, engine.sample_rate
    if diarizer is None:
        return None
    views: list[np.ndarray] = []
    signal = normalize_level(mix)
    # 三个不同偏移各读一次，避免 diarizer 在边界处的抖动左右结论。
    for offset in (0, round(0.8 * rate), round(1.5 * rate)):
        reading = diarizer.local_activity([signal], offset)
        if reading is None:
            return None
        labels, centers, hop = reading
        live = labels[0].T
        # 累计不到 0.18 s 的说话人只算噪声，直接丢掉。
        live = live[live.sum(1) * hop >= 0.18]
        if not minimum <= len(live) <= min(3, engine.config.max_speakers):
            return None
        masks = np.stack(
            [
                np.interp(np.arange(len(mix)), centers, row, left=0, right=0) > 0.5
                for row in live
            ]
        ).astype("float32")
        if views:
            # 和第一个视图做 IoU 匹配：形状不同或最小 IoU < 0.67 说明两次读到的对不上。
            if masks.shape != views[0].shape:
                return None
            intersect = views[0] @ masks.T
            union = views[0].sum(1)[:, None] + masks.sum(1) - intersect
            agreement = intersect / np.maximum(union, 1)
            i, j = linear_sum_assignment(-agreement)
            if agreement[i, j].min() < 0.67:
                return None
            masks = masks[j]
        views.append(masks)
    # 三个视图取平均得到支持度：1 表示三次都活跃，0 表示三次都没判到。
    support = np.mean(views, axis=0)
    anchors = solo_masks(support)
    overlap = (support > 0.5).sum(0) >= 2
    # 每人至少 0.32 s 独白，同时重叠的部分也要凑够 0.32 s。
    if np.any(anchors.sum(1) < 0.32 * rate) or np.any(
        ((support > 0.5) & overlap).sum(1) < 0.32 * rate
    ):
        return None
    return support


def solo_masks(support):
    """返回「只有这一位说话人活跃」的布尔掩码矩阵，后续拿它当锚点区间喵。"""
    return (support == 1) & ((support > 0).sum(0) == 1)


def follow_cues(
    mix: np.ndarray, images: np.ndarray, anchors: np.ndarray, rate: int
) -> np.ndarray | None:
    """按锚点把分离器的输出重排回原说话人顺序，对不上就返回 `None` 喵。

    每个锚点按累计能量切成两半当作两个独立线索，两半都得明确指向同一通道；
    最后用匈牙利算法求全局排列，任何一行不合门槛就整体否决。
    """
    # images 要求二维、行数不少于锚点数、长度与 mix 一致，且不能有 nan/inf。
    if (
        images.ndim != 2
        or len(images) < len(anchors)
        or images.shape[1] != len(mix)
        or not np.isfinite(images).all()
    ):
        return None
    energy = float(mix @ mix)
    rows = []
    for mask in anchors:
        pos = np.flatnonzero(mask)
        cue = mix[pos]
        power = np.cumsum(cue.astype(float) ** 2)
        # 锚点能量不到全曲的 0.3%，这点线索不足为凭。
        if not len(pos) or power[-1] < max(1e-9, 0.003 * energy):
            return None
        # 按累计能量对半分：一次呼吸或长停顿不能充当第二个独立线索，
        # 前后两半都必须真的能听见。
        cut = int(np.searchsorted(power, 0.5 * power[-1]))
        halves = []
        for idx in (pos[:cut], pos[cut:]):
            x = mix[idx]
            if (
                len(x) < 0.08 * rate
                or (x * x > 0.01 * np.max(cue * cue)).sum() < 0.018 * rate
            ):
                return None
            halves.append((images[:, idx] @ x) / max(1e-10, float(x @ x)))
        rows.append(halves)
    fits = np.stack(rows)
    i, j = linear_sum_assignment(-fits.mean(1))
    # 每个锚点两半的最小拟合都要 >= 0.70，其他通道的串扰不超过 0.28。
    for k, slot in zip(i, j, strict=True):
        if (
            fits[k, :, slot].min() < 0.70
            or np.max(abs(np.delete(fits[k], slot, axis=1))) > 0.28
        ):
            return None
    return images[j]
