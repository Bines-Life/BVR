"""在转移判定所依据的精确采样点上注入源信号并打分喵。"""

import numpy as np
from turn_completion_challenges import arrangements

from bvr.decomposer.cinematic_singer import _estimates
from bvr.models.manifest import CINEMATIC_MODEL
from bvr.separation.cinematic import CinematicSeparator


def insert(wave, guide, first, last, scale, rate):
    """从 wave 里挑能量最大的一段，缩放到 scale 倍 guide 能量后塞进 guide 的 [first, last] 相对区间喵。

    两端各加 8 ms（不超过半段）的淡入淡出避免爆音，返回区间的 slice 和注入后的源信号喵。
    """
    sl = slice(int(len(guide) * first), int(len(guide) * last))
    n = sl.stop - sl.start
    # 按 50 ms 步长滑动取能量最大的 n 个采样点，作为要注入的片段喵。
    clip = max(
        (wave[k : k + n] for k in range(0, len(wave) - n + 1, rate // 20)),
        key=np.linalg.norm,
    )
    src = np.zeros_like(guide)
    src[sl] = clip * (
        scale * np.linalg.norm(guide[sl]) / max(1e-10, np.linalg.norm(clip))
    )
    edge = min(round(0.008 * rate), n // 2)
    if edge:
        ramp = np.linspace(0, 1, edge)
        src[sl][:edge] *= ramp
        src[sl][-edge:] *= ramp[::-1]
    return sl, src


class CopyChallenges:
    """把注入的拷贝源分别加进说话人轨或背景轨，检查转移检测会不会被误导喵。"""

    def __init__(self, sources, models, probe):
        """记下素材、模型目录和探针函数；电影人声 guide 等到第一次调用时才惰性加载喵。"""
        self.cases = list(arrangements(sources))
        self.models = models
        self.probe = probe
        self.guide = None
        self.rows = []

    def __call__(self, engine, mix, owner, bg, bounds, anchors, index, baseline):
        """对指定锚点区间逐场景注入拷贝源，调用 probe 看是否触发搬移，并回归出 intruder/paired 增益喵。"""
        rate = engine.sample_rate
        if self.guide is None:
            # 电影人声模型只加载一次，整个基准过程复用同一份 guide 估计喵。
            model = CinematicSeparator(self.models / CINEMATIC_MODEL.filename)
            self.guide, _ = _estimates(model, mix, rate)
        start, end = anchors[index]
        sl = slice(round(start * rate), round(end * rate))
        ref = self.guide[sl]
        original = np.zeros_like(ref) if baseline is None else baseline
        for name, wave, mode, first, last, gain in self.cases:
            window, src = insert(wave, ref, first, last, gain, rate)
            for shared in (False, True):
                # shared=True 时把 27% 的注入源同时塞进说话人轨，干扰项和背景各占一份喵。
                d, b, x = owner.copy(), bg.copy(), mix.copy()
                d[sl] += (0.27 if shared else 0) * src
                b[sl] += (0.73 if shared else 1) * src
                if mode == "replace":
                    # 近似替换：电影估计不是干净的 stem，所以用 ref - owner 当作背景差值喵。
                    b[sl] -= ref - owner[sl]
                x[sl] += (d[sl] - owner[sl]) + (b[sl] - bg[sl])
                y = self.probe(engine, x, d, b, bounds, anchors, index)
                moved = y is not None
                if not moved:
                    y = np.zeros_like(ref)
                # 以 guide、注入源、原背景为基，回归搬移增量，读出“干扰项增益”和“配对增益”喵。
                basis = np.stack((ref, src, bg[sl]), axis=1)[window]
                gains = np.linalg.lstsq(
                    basis, np.stack((y, y - original), axis=1)[window], rcond=None
                )[0][1]
                self.rows.append(
                    {
                        "span": [start, end],
                        "source": name,
                        "mode": mode,
                        "already_in_speaker": shared,
                        "edited": moved,
                        "intruder_gain": float(gains[0]),
                        "paired_gain": float(gains[1]),
                    }
                )
