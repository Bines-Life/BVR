"""先用两段独立的 cue 认出两个声音，再拿没听过的语音去检验这个配对喵。"""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..separation.wideband import WidebandSeparator
from .recursive_four import affinity, cached_estimate
from .shift_consensus import disputed_tiles
from .subset_progress import Pulse


def _active(wave: np.ndarray) -> bool:
    """每半段都要有能作为配对依据的非直流信号。"""
    ac = wave.astype(np.float64)
    ac -= ac.mean(axis=-1, keepdims=True)
    energy = np.square(ac).sum(axis=-1)
    return bool(np.all(np.isfinite(energy) & (energy >= 1e-9)))


def _matches_input(actual: np.ndarray, expected: np.ndarray, limit: float) -> bool:
    # 偏差以去直流后的实际语音量为基准。不能靠同一偏置填满两个输入。
    target = expected.astype(np.float64)
    delta = actual - target
    target -= target.mean(axis=-1, keepdims=True)
    return bool(
        np.all(
            np.square(delta).sum(axis=-1) <= limit**2 * np.square(target).sum(axis=-1)
        )
    )


def _physical_response(
    aligned: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    gap: int,
    pair: np.ndarray,
    target: np.ndarray,
) -> bool:
    """两个引导片段、静音和未参与定序的测试半句都必须与送入模型的音频相符。"""
    for k, cue in enumerate((a, b)):
        first = 0 if k == 0 else len(a) + gap
        stop = first + len(cue)
        # 点乘本身无法发现另一槽或静音处的不相关残音。
        section = aligned[:, first:stop]
        if not _matches_input(section[k], cue, 0.22):
            return False
        power = (
            np.square(section[1 - k]).sum()
            + np.square(aligned[:, stop : stop + gap]).sum()
        )
        if not power <= 0.22**2 * np.square(cue - cue.mean()).sum():
            return False

    # 逐人沿用独立观测的 42% 波形偏差上限，两路合计的残差功率至多 4%。
    heard = aligned[:, -len(pair) :]
    return (
        _active(heard)
        and _matches_input(heard, target, 0.42)
        and _matches_input(heard.sum(0), pair, 0.20)
    )


def _response(
    raw: np.ndarray | None,
    a: np.ndarray,
    b: np.ndarray,
    gap: int,
    pair: np.ndarray,
    target: np.ndarray,
    rate: int,
    *,
    strict: bool = False,
) -> np.ndarray | None:
    """排列方式只看两段 cue 就定死，绝不许偷看后半段测试语音再反推喵。

    返回值是排列后对应 target 的那一路输出；形状不对、能量太低、cue 响应不够干净、
    或者测试段的相关矩阵不合格，一律返回 None。
    """
    # raw 的形状必须是 2 路输出，长度正好是 a、b、两个 gap、pair 拼起来的总长。
    if (
        raw is None
        or raw.shape != (2, len(a) + len(b) + 2 * gap + len(pair))
        or not np.isfinite(raw).all()
    ):
        return None
    powers = np.array([a @ a, b @ b])
    # cue 能量小到 1e-9 以下就归一化不了，别硬算。
    if powers.min() < 1e-9:
        return None
    # 两路输出分别在 a、b 两段 cue 上的响应矩阵，除以各自的能量之后做匹配喵。
    cues = (
        np.stack(
            [raw[:, : len(a)] @ a, raw[:, len(a) + gap : len(a) + gap + len(b)] @ b]
        )
        / powers[:, None]
    )
    # 匈牙利算法找最佳一对一配对；i 行 j 列是各自对应的响应，另一列是串到别人身上的响应。
    if strict and not np.isfinite(cues).all():
        return None
    i, j = linear_sum_assignment(-cues)
    own, other = cues[i, j], cues[i, 1 - j]
    # 自己的响应至少 0.88，串到对方那边最多 0.12，达不到就是没分干净喵。
    if np.min(own) < 0.88 or np.max(abs(other)) > 0.12:
        return None
    if strict and (
        np.max(own) > 1.12 or not _physical_response(raw[j], a, b, gap, pair, target)
    ):
        return None
    # 再拿排在后面的部分当测试语音，用分块相关检查身份一致、没有争议时间片。
    heard = raw[j, -len(pair) :]
    corr = affinity(target, heard)
    if (
        min(corr[0, 0], corr[1, 1]) < 0.92
        or max(abs(corr[0, 1]), abs(corr[1, 0])) > 0.22
        or np.any(disputed_tiles(target, heard, rate))
    ):
        return None
    return heard


def pair_auditions(
    x: np.ndarray,
    sources: np.ndarray,
    separator: WidebandSeparator,
    rate: int,
    *,
    local_only: bool = False,
    pulse: Pulse | None = None,
) -> np.ndarray | None:
    """每个 speaker 做出一条覆盖全长的独立估计，同时给它配一个对手做对照喵。

    对每一对 speaker 都把其余源从 x 里减掉，然后正反各切一次半段：一次拿前半段
    当 cue、后半段当测试，另一次反过来。两次结果按相反顺序拼回各自 speaker 下，
    只要有一个组合没通过 `_response` 就整体返回 None。
    """
    # 复核已接受的结果时，遮罩不能在拼接 cue 时被静默抹掉。
    if local_only and (
        rate != 16000
        or not isinstance(x, np.ndarray)
        or x.ndim != 1
        or len(x) < 2
        or not isinstance(sources, np.ndarray)
        or sources.ndim != 2
        or len(sources) < 2
        or sources.shape[1] != len(x)
        or any(np.ma.isMaskedArray(a) or a.dtype.kind != "f" for a in (x, sources))
    ):
        return None
    cut = len(x) // 2
    if local_only:
        x, sources = np.asarray(x), np.asarray(sources)
        with np.errstate(over="ignore", invalid="ignore"):
            if any(
                not np.isfinite(np.square(a).sum())
                or not _active(a[..., :cut])
                or not _active(a[..., cut:])
                for a in (x, sources)
            ):
                return None
    # 两次 separation 之间垫 75 ms 静音，防止两段 cue 在边界处串到一起喵。
    gap = np.zeros(round(0.075 * rate), dtype=np.float32)
    rows: list[list[np.ndarray]] = [[] for _ in sources]
    for i, j in combinations(range(len(sources)), 2):
        excluded = [k for k in range(len(sources)) if k not in (i, j)]
        pair = x - sources[excluded].sum(0)
        if local_only:
            target = sources[[i, j]].sum(0)
            if any(
                not _active(pair[half])
                or not _matches_input(target[half], pair[half], 0.20)
                for half in (slice(None, cut), slice(cut, None))
            ):
                return None
        # cue 顺序和 cue、测试的时间段要一起反过来，这样每个输出槽在切点两边
        # 对应的才是同一个人喵。
        halves = []
        for indices, cue, test in (
            ([i, j], slice(None, cut), slice(cut, None)),
            ([j, i], slice(cut, None), slice(None, cut)),
        ):
            a, b = sources[indices, cue]
            samples = np.concatenate((a, gap, b, gap, pair[test]))
            if pulse is not None:
                pulse(f"正在交叉试听 {len(sources)} 人候选中的第 {i + 1}、{j + 1} 路")
            raw = (
                cached_estimate(separator, samples, 2)
                if local_only
                else separator.separate(samples)
            )
            heard = _response(
                raw,
                a,
                b,
                len(gap),
                pair[test],
                sources[indices, test],
                rate,
                strict=local_only,
            )
            if heard is None:
                return None
            halves.append(heard)
        # 正着跑的那次，第 0 路属于 i、第 1 路属于 j；反着跑那次正好对调喵。
        rows[i].append(np.concatenate((halves[1][1], halves[0][0])))
        rows[j].append(np.concatenate((halves[1][0], halves[0][1])))
    if pulse is not None:
        pulse(f"正在汇总 {len(sources)} 人候选的交叉试听结果")
    return np.asarray(rows)
