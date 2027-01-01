"""先用两段独立的 cue 认出两个声音，再拿没听过的语音去检验这个配对喵。"""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..separation.wideband import WidebandSeparator
from .recursive_four import affinity, cached_estimate
from .shift_consensus import disputed_tiles


def _response(
    raw: np.ndarray | None,
    a: np.ndarray,
    b: np.ndarray,
    gap: int,
    pair: np.ndarray,
    target: np.ndarray,
    rate: int,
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
    i, j = linear_sum_assignment(-cues)
    own, other = cues[i, j], cues[i, 1 - j]
    # 自己的响应至少 0.88，串到对方那边最多 0.12，达不到就是没分干净喵。
    if np.min(own) < 0.88 or np.max(abs(other)) > 0.12:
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
    if local_only:
        x, sources = np.asarray(x), np.asarray(sources)
        with np.errstate(over="ignore", invalid="ignore"):
            if any(
                not np.isfinite(np.square(a).sum()) or np.any(np.ptp(a, axis=-1) == 0)
                for a in (x, sources)
            ):
                return None
    n = len(x)
    cut = n // 2
    # 两次 separation 之间垫 75 ms 静音，防止两段 cue 在边界处串到一起喵。
    gap = np.zeros(round(0.075 * rate), dtype=np.float32)
    rows: list[list[np.ndarray]] = [[] for _ in sources]
    for i, j in combinations(range(len(sources)), 2):
        excluded = [k for k in range(len(sources)) if k not in (i, j)]
        pair = x - sources[excluded].sum(0)
        # cue 顺序和 cue、测试的时间段要一起反过来，这样每个输出槽在切点两边
        # 对应的才是同一个人喵。
        halves = []
        for indices, cue, test in (
            ([i, j], slice(None, cut), slice(cut, None)),
            ([j, i], slice(cut, None), slice(None, cut)),
        ):
            a, b = sources[indices, cue]
            samples = np.concatenate((a, gap, b, gap, pair[test]))
            raw = (
                cached_estimate(separator, samples, 2)
                if local_only
                else separator.separate(samples)
            )
            heard = _response(
                raw, a, b, len(gap), pair[test], sources[indices, test], rate
            )
            if heard is None:
                return None
            halves.append(heard)
        # 正着跑的那次，第 0 路属于 i、第 1 路属于 j；反着跑那次正好对调喵。
        rows[i].append(np.concatenate((halves[1][1], halves[0][0])))
        rows[j].append(np.concatenate((halves[1][0], halves[0][1])))
    return np.asarray(rows)
