"""检查现有的 speech stem 里装的到底是直达人声，还是延迟出现的镜像回声喵。"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .echo_filter import EchoPath
from .sung_evidence import correlation
from .types import _SpeechCandidate


def source_matrix(voices, path, lo, hi):
    """在采样区间 [lo, hi) 上为每个 voice 拼出直达项以及各条反射 tap 对应的源矩阵喵。"""
    data = []
    for z in voices:
        data.append(z[lo:hi])
        for lag, g in path.taps:
            v = np.zeros(hi - lo, dtype=z.dtype)
            # 只保留落在窗口内的延迟分量；lag 前移出区间 lo 的部分直接补零。
            first = max(lag, lo)
            if hi > first:
                # 用 gain 的符号作为极性，幅度留给后面的最小二乘去拟合。
                v[first - lo :] = np.sign(g) * z[first - lag : hi - lag]
            data.append(v)
    return np.stack(data)


def guide_energy(target, voices, path, rate):
    """统计直达、反射和无法解释的能量，并约束在因果延迟范围内喵。

    分成两个频段拟合，是因为旧的分离器会给每条 stem 染上不同音色。
    工作内存用单个短语的长度兜住，滤波器预热的样本也算在内。
    """
    rows = len(path.taps) + 1
    # 3 阶 1100 Hz 低通，低频段和人声高频段分开拟合。
    sos = butter(3, 1100, fs=rate, btype="lowpass", output="sos")
    results = []
    size = round(0.48 * rate)
    for lo in range(0, len(target), size):
        # 多往前取 25 ms 做预热，低通滤波后把预热的样本丢掉。
        start = max(0, lo - round(0.025 * rate))
        stop = min(len(target), lo + size)
        skip = lo - start
        src = source_matrix(voices, path, start, stop)
        low = sosfilt(sos, src, axis=1)[:, skip:]
        src = src[:, skip:]
        yt = sosfilt(sos, target[start:stop])[skip:]
        t0 = target[lo:stop]
        vals = np.zeros(4)
        # 依次累加 [目标能量, 误差能量, 直达能量, 回声能量]，两个频段各算一遍。
        for matrix, t in ((low, yt), (src - low, t0 - yt)):
            m = matrix.T
            # 系数限制在 [0, 2]，不允许负增益把回声抵消掉。
            coef = np.clip(np.linalg.lstsq(m, t, rcond=None)[0], 0.0, 2.0)
            # 每 rows 列取一次就是各 voice 的直达项，其余列都是反射项。
            immediate = m[:, ::rows] @ coef[::rows]
            pred = m @ coef
            echo = pred - immediate
            err = t - pred
            vals += np.array([t @ t, err @ err, immediate @ immediate, echo @ echo])
        results.append(vals)
    return np.array(results).T


def reflection_exceptions(
    old: list[_SpeechCandidate], direct: np.ndarray, path: EchoPath, rate: int
) -> list[tuple[int, int]] | None:
    """找出旧 stem 中无法被延迟 tap 解释的可疑时间段，返回 (起点, 终点) 列表或 None。

    至少要有两条旧 stem，且恰好一条表现为直达主声，其余都是只靠回声撑起来的延迟镜像喵。
    """
    if len(old) < 2:
        return None
    suspect: set[tuple[int, int]] = set()
    primary = 0
    delayed = 0
    for c in old:
        energy, err, main, echo = guide_energy(c.audio, [direct], path, rate)
        total = energy.sum()
        # 能量几乎为零的片段没法判断，保守起见直接放弃。
        if total < 1e-9:
            return None
        # 直达占能源 74% 以上、误差不到 20%：算一条正常的主声。
        if main.sum() > 0.74 * total and err.sum() < 0.20 * total:
            primary += 1
        # 回声占 40% 以上且是直达的 3 倍、误差 < 56%、大误差段能量 < 25%：算延迟镜像。
        elif (
            echo.sum() > 0.40 * total
            and echo.sum() > 3 * main.sum()
            and err.sum() < 0.56 * total
            and energy[err > 0.72 * energy].sum() < 0.25 * total
        ):
            size = round(0.48 * rate)
            # 只标记既响、又解释不了、且没有回声贡献的那些帧，才是可疑区间。
            for t in np.flatnonzero(
                (energy > 0.10 * energy.max())
                & (err > 0.82 * energy)
                & (echo < 0.12 * energy)
            ):
                suspect.add((int(t) * size, min((int(t) + 1) * size, len(direct))))
            delayed += 1
        else:
            return None
    # 必须正好一主一/多延迟，形状不符合预期就别瞎猜喵。
    return sorted(suspect) if primary == 1 and delayed == len(old) - 1 else None


def preserves_echo_guides(old, wet, dry, path, rate):
    """确认渲染后的 wet 轨道仍能被对应身份的直达语音加回声解释得通喵。"""
    # 已经带有明确词句的轨道，必须能由同一身份的语音解释（匿名轨道则由多个声音的组合解释）。
    for g in old:
        eligible = [
            z.audio
            for z, c in zip(dry, wet, strict=True)
            if not g.speaker_id or g.speaker_id == c.speaker_id
        ]
        if not eligible:
            return False
        energy, err, _, _ = guide_energy(g.audio, eligible, path, rate)
        total = energy.sum()
        # 误差总能量 > 38%，或大误差帧能量 > 10%，说明这条轨道还有解释不了的东西。
        if (
            total <= 1e-9
            or err.sum() > 0.38 * total
            or energy[err > 0.70 * energy].sum() > 0.10 * total
        ):
            return False
    return True


def guide_order(
    guides: list[_SpeechCandidate], wet: list[_SpeechCandidate]
) -> list[_SpeechCandidate]:
    """当旧的匿名槽位明显只对应一个新声音时，把这条新轨道排到最前面喵。"""
    used: list[int] = []
    for g in guides:
        scores = [correlation(g.audio, c.audio) for c in wet]
        j = int(np.argmax(scores))
        # 最高相关要 >= 0.55、领先次高至少 0.15，而且不能被别的 guide 抢先占用。
        if (
            j in used
            or scores[j] < 0.55
            or any(s > scores[j] - 0.15 for k, s in enumerate(scores) if k != j)
        ):
            continue
        # 身份若冲突就不要强行配对。
        if g.speaker_id and g.speaker_id != wet[j].speaker_id:
            continue
        used.append(j)
    # 命中的新轨道按 guide 顺序前置，剩下的保持原顺序补在后面。
    return [wet[k] for k in (*used, *(i for i in range(len(wet)) if i not in used))]
