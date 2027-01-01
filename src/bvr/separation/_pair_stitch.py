"""在原始采样时钟上复原双路估计的电平，按重叠区波形确定匿名槽位。"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ..errors import PairSeparationError

_WINDOW = 64000
_STEP = _WINDOW // 2
_FRAME = 320  # 16 kHz 下 20 ms；任意 40 ms 的换位至少有一帧完全落在其中。
_SUPPORT = 16  # 至少 320 ms，不重复累计相交帧


def _integer(value: object) -> bool:
    return issubclass(type(value), (int, np.integer)) and not issubclass(
        type(value), (bool, np.timedelta64)
    )


def window_starts(n: int) -> tuple[int, ...]:
    """首尾对齐，至多每两秒起一窗。只有不足四秒的录音需要补零。"""
    # 两路 float64 累加缓冲的字节数必须能用 np.intp 表示。
    if not _integer(n) or not 0 < int(n) <= np.iinfo(np.intp).max // 16:
        raise PairSeparationError("双路分离需要正整数采样数")
    last = int(n) - _WINDOW
    if last <= 0:
        return (0,)
    steps = (last + _STEP - 1) // _STEP
    return tuple(round(i * last / steps) for i in range(steps + 1))


def _valid(data: np.ndarray, shape: tuple[int, ...]) -> bool:
    return (
        issubclass(type(data), np.ndarray)
        and not np.ma.isMaskedArray(data)
        and data.shape == shape
        and data.dtype.kind == "f"
        and data.itemsize == 4
        and bool(np.isfinite(data).all())
    )


def _calibrate(x: np.ndarray, raw: np.ndarray) -> np.ndarray:
    # 只拟合一个正增益，保持两路之间的相对响度；补零区不参与拟合。
    pair = raw[:, : len(x)].astype(np.float64, subok=False)
    mix = pair.sum(axis=0)
    energy = float(mix @ mix)
    if np.ptp(x) == 0 or energy <= float(np.finfo(np.float32).eps) ** 2 * float(x @ x):
        raise PairSeparationError("分离窗没有可用的合成信号")
    gain = float(mix @ x) / energy
    # 沿用常规分离触发重试的幅度比。残差达到录音三成时不信任此窗。
    if gain <= 0 or np.linalg.norm(x - gain * mix) >= 0.30 * np.linalg.norm(x):
        raise PairSeparationError("分离窗与录音的极性或能量不符")
    # 聚合增益正确也可能是两路大幅反向直流抵消，不能仅校验去均值后的波形。
    norms = np.linalg.norm(pair, axis=1)
    if float(pair[0] @ pair[1]) < -0.40 * norms[0] * norms[1]:
        raise PairSeparationError("分离窗的两路估计互相抵消")
    return pair * gain


def _frames(data: np.ndarray, *, center: bool = True) -> np.ndarray:
    """不重叠的完整帧；多出的尾帧仅用于否决局部冲突。"""
    whole = data.shape[1] // _FRAME
    frames = data[:, : whole * _FRAME].reshape(len(data), whole, _FRAME)
    if data.shape[1] % _FRAME:
        frames = np.concatenate((frames, data[:, None, -_FRAME:]), axis=1)
    return frames - frames.mean(axis=2, keepdims=True) if center else frames


def _sustained(frames: np.ndarray) -> np.ndarray:
    # 至少有同帧峰值功率的 1% 作为平均功率，排除单个离群点充当整帧证据。
    return (
        np.mean(frames * frames, axis=-1) > 0.01 * np.max(np.abs(frames), axis=-1) ** 2
    )


def _transferred(
    before: np.ndarray, after: np.ndarray, audible: np.ndarray, count: int
) -> bool:
    """检查已有清晰分量是否被另一槽吸收，即使另一槽混有额外声音。"""
    # 以原轨为基准算同相投影。分母是原轨能量，不能用新轨里无关的
    # 另一个声音稀释它。原轨须占主导，并扣掉另一槽原有的同相信号。
    power = np.sum(before * before, axis=2)
    other = np.sum(before[0] * before[1], axis=1)
    received = np.sum(before * after[::-1], axis=2)
    retained = np.sum(before * after, axis=2)
    # 另一槽原有反向串音时，转入后仍可能听不到完整分量。此时只把
    # 与原轨强同向的增量视为转入，不能仅凭去掉了反向波形就否决。
    delta = after[::-1] - before[::-1]
    added = received - other
    aligned = added >= 0.90 * np.sqrt(power * np.sum(delta * delta, axis=2))
    moved = (
        audible
        & (other < power)
        & (added >= 0.50 * power)
        & ((received >= 0.50 * power) | aligned)
    )
    # 本人仅剩相当于竞争者上限的分量时，单帧即可否决。
    if np.any(moved & (retained <= 0.20 * power)):
        return True
    # 有部分保留时，要求连续两个整帧都失去过半分量，避免边界瞬变。
    loss = (moved & (retained < 0.50 * power))[:, :count]
    return bool(np.any(loss[:, 1:] & loss[:, :-1]))


def _swapped(
    old: np.ndarray, new: np.ndarray, source: np.ndarray, floor: float
) -> bool:
    """一个持续的唯一对应即可定序，两种排列都获支持时拒绝拼接。"""
    a, b = _frames(old), _frames(new)
    left = np.linalg.norm(a, axis=2)[:, None, :]
    right = np.linalg.norm(b, axis=2)[None, :, :]
    corr = np.einsum("itf,jtf->ijt", a, b) / np.maximum(left * right, 1e-20)
    # 相邻两窗中，至少达到较响窗峰值帧功率的 1%，且相互幅度差不超过一倍。
    # 重叠区的原声也必须存在；相邻两窗可能恰好给出相同的分离伪影。
    heard = np.linalg.norm(source, axis=2) >= floor
    audible = (np.minimum(left, right) >= floor) & heard & _sustained(source)
    active = audible & _sustained(a)[:, None, :] & _sustained(b)[None, :, :]
    comparable = active & (np.minimum(left, right) >= 0.5 * np.maximum(left, right))
    if np.any(comparable & (corr <= -0.90)):
        raise PairSeparationError("相邻分离窗存在反相冲突")
    # 沿用稳定候选的 .90 同向相关门槛及独立双人估计的 .20 竞争上限。
    # 另一行、另一列都不能出现强竞争者；暂时空闲的槽不参与投票。
    rivals = audible & (np.abs(corr) > 0.20)
    strong = comparable & (corr >= 0.90)
    same = strong & ~rivals[::-1] & ~rivals[:, ::-1]
    keep = same[0, 0] | same[1, 1]
    swap = same[0, 1] | same[1, 0]
    count = old.shape[1] // _FRAME
    # 串音可使两个槽同时相关。只有唯一对应能贡献时长，但相反的
    # 强对应即使有竞争也构成反证，避免漏掉同一窗口内的短时换位。
    if (keep.any() and (strong[0, 1] | strong[1, 0]).any()) or (
        swap.any() and (strong[0, 0] | strong[1, 1]).any()
    ):
        raise PairSeparationError("相邻分离窗的局部槽位相互矛盾")
    if np.count_nonzero((keep | swap)[:count]) < _SUPPORT:
        raise PairSeparationError("相邻分离窗缺少可确认顺序的共同信号")
    swapped = bool(swap.any())
    if swapped:
        b = b[::-1]
        active = active[:, ::-1]
    # 正反两个方向都验，不能假定先到的估计一定更准。
    cross = np.stack((active[0, 1], active[1, 0]))
    if _transferred(a, b, cross, count) or _transferred(b, a, cross[::-1], count):
        raise PairSeparationError("相邻分离窗的局部声音转移到另一槽")
    return swapped


def _levels(a: np.ndarray, b: np.ndarray, mix: np.ndarray) -> np.ndarray:
    return np.stack([np.linalg.norm(z, axis=1) for z in (a, b, mix, mix - a - b)])


def _verify_mix(levels: np.ndarray) -> None:
    first, second, mix_level, residual = levels
    floor = 0.1 * mix_level.max()
    # 残差至多为局部录音的一半，单轨至多为两倍。静音处两项共用
    # 同一个底限，防止两条明显的反相信号在合成时相互抵消。
    if np.any(residual > np.maximum(floor, 0.5 * mix_level)) or np.any(
        np.maximum(first, second) > np.maximum(floor, 2 * mix_level)
    ):
        raise PairSeparationError("拼接后存在局部丢音或相消")


def _verify(x: np.ndarray, audio: np.ndarray) -> None:
    if not (-1 <= audio.min() and audio.max() <= 1):
        raise PairSeparationError("双路波形超出可用幅度")
    # 按块核对实际交付的声部。既要防两路重复同一信号，也要防局部对消和丢音。
    raw_levels = []
    levels = []
    sustained = []
    cross = []
    count = len(x) // _FRAME
    for start in range(0, len(x), _WINDOW):
        end = min(start + _WINDOW, len(x))
        complete = (end - start) // _FRAME
        first_sample = min(start, end - _FRAME)
        raw = _frames(
            np.vstack((audio[:, first_sample:end], x[first_sample:end])), center=False
        )
        # 逐帧去均值会抹掉整帧的偏移和反向抵消，因此原始帧也要独立核验。
        raw_levels.append(_levels(*raw))
        a, b, mix = raw - raw.mean(axis=2, keepdims=True)
        cross.append(np.sum(a[:complete] * b[:complete], axis=1))
        sustained.append(_sustained(np.stack((a, b, mix))))
        levels.append(_levels(a, b, mix))
    _verify_mix(np.concatenate(raw_levels, axis=1))
    centered = np.concatenate(levels, axis=1)
    _verify_mix(centered)
    first, second, mix_level, _ = centered
    # 有效时长只算完整帧。沿用常规分轨的 10% 空路幅度和 0.40 波形去重界限。
    norm = np.linalg.norm(mix_level[:count])
    if norm <= 1e-9 * np.sqrt(count * _FRAME):  # 和音频归一化的静音下限一致。
        raise PairSeparationError("录音没有足够的有效波形")
    valid = np.concatenate(sustained, axis=1)
    heard = valid[2] & (mix_level >= 0.10 * mix_level.max())
    for level, clear in zip((first, second), valid[:2], strict=True):
        # 静音里的分离伪影不能贡献第二路的有效时长或强度。
        active = (heard & clear & (level > 0.10 * level.max()))[:count]
        support = level[:count][active]
        if len(support) < _SUPPORT or np.linalg.norm(support) < 0.10 * norm:
            raise PairSeparationError("双路分离缺少足量独立信号")
    # 既验整轨，也只在原录音有声的帧上验，防静音处的反相信号
    # 抵消重复语音的内积。重叠的末尾补帧不参与任一统计。
    dots = np.concatenate(cross)
    for frames in (slice(None), heard[:count]):
        product = np.linalg.norm(first[:count][frames]) * np.linalg.norm(
            second[:count][frames]
        )
        if abs(np.sum(dots[frames])) >= 0.40 * product:
            raise PairSeparationError("双路估计过于相似")


def stitch_pair(
    x: np.ndarray,
    windows: Iterable[tuple[int, np.ndarray]],
    *,
    before_window: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """依次消费 (窗口起点, 双路估计)，返回与 16 kHz 输入等长的两个独立数组。

    第一处非静音估计确定匿名顺序。跨静音无法确认相邻槽位时报告失败；
    这里不判断录音中的真实人数或说话人身份。
    """
    if (
        not issubclass(type(x), np.ndarray)
        or x.ndim != 1
        or len(x) < _FRAME * _SUPPORT
        or not _valid(x, x.shape)
        or np.max(np.abs(x)) > 1
        or np.ptp(x) == 0
    ):
        raise PairSeparationError("双路分离需要至少 320 ms 的有效单声道 float32 录音")
    total = np.zeros((2, len(x)), dtype=np.float64)
    weight = np.zeros(len(x), dtype=np.float64)
    size = min(len(x), _WINDOW)
    taper = np.maximum(1e-5, np.sin(np.pi * (np.arange(size) + 0.5) / size) ** 2)
    it = iter(windows)
    end = 0
    previous_peak = 0.0
    starts = window_starts(len(x))
    for index, start in enumerate(starts):
        # 回调在生成器外执行，避免 StopIteration 被吞掉或转换成 RuntimeError。
        if before_window is not None:
            before_window(index, len(starts))
        item = next(it, None)
        if (
            item is None
            or not issubclass(type(item), tuple)
            or len(item) != 2
            or not _integer(item[0])
            or int(item[0]) != start
            or not _valid(item[1], (2, _WINDOW))
        ):
            raise PairSeparationError("分离窗缺失、时钟错位或输出格式错误")
        stop = start + size
        source = x[start:stop].astype(np.float64, subok=False)
        if np.any(source):
            signal = _calibrate(source, item[1])
            peak = float(np.max(np.linalg.norm(_frames(source[None, :]), axis=2)))
            if not peak:
                raise PairSeparationError("分离窗无有效波形")
            if previous_peak:
                old = total[:, start:end] / weight[start:end]
                floor = 0.1 * max(previous_peak, peak)
                shared = _frames(source[None, : end - start])
                if _swapped(old, signal[:, : end - start], shared, floor):
                    signal = signal[::-1]
            total[:, start:stop] += taper * signal
            previous_peak = peak
        weight[start:stop] += taper
        end = stop
    extra = object()
    if next(it, extra) is not extra:
        raise PairSeparationError("分离窗数量多于录音需要")
    total /= weight
    _verify(x, total)
    return total[0].astype(np.float32), total[1].astype(np.float32)
