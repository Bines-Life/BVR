"""要求立体声差值（side）与所提议的直达人声加回声在空间上相容喵。"""

from __future__ import annotations

import numpy as np

from .echo_evidence import source_matrix


def spatial_fit(side, parts, path, rate):
    """用各部分直达项与反射项拟合 side 通道，返回残差比例和逐窗检查是否都通过喵。

    按 1 秒一窗累积内积矩阵，避免把整段 side 的源矩阵全部常驻内存。
    """
    voices = [c.audio for c in parts]
    # 每个 voice 贡献 1 个直达列，加上每条 tap 对应的延迟列。
    width = len(voices) * (1 + len(path.taps))
    gram = np.zeros((width, width))
    cross = np.zeros(width)
    power = []
    moments = []
    for lo in range(0, len(side), rate):
        hi = min(len(side), lo + rate)
        m = source_matrix(voices, path, lo, hi).astype(float)
        y = side[lo:hi].astype(float)
        local = m @ m.T
        v = m @ y
        gram += local
        cross += v
        power.append(y @ y)
        moments.append((local, v))
    # 用累积的 Gram 矩阵解最小二乘，rcond=1e-8 防止病态。
    coef = np.linalg.lstsq(gram, cross, rcond=1e-8)[0]
    ener = np.asarray(power)
    # err = ||y||^2 - 2 c^T v + c^T G c，逐窗算残差能量。
    err = np.array(
        [
            t - 2 * coef @ v + coef @ m @ coef
            for (m, v), t in zip(moments, ener, strict=True)
        ]
    )
    # 总残差 <= 33%^2 的 side 能量，且每个有声窗里残差都 <= 55%^2。
    return err.sum() <= 0.33**2 * ener.sum() and not np.any(
        (ener > 0.05 * ener.max()) & (err > 0.55**2 * ener)
    )
