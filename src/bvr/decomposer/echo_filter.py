"""从真实 cepstrum 中周期性出现的峰值里，估计一条稀疏的平稳回声路径喵。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import butter, sosfilt


@dataclass(frozen=True)
class EchoPath:
    """一条稀疏的平稳回声路径，按 (延迟采样数, 增益) 的 tap 元组保存喵。"""

    taps: tuple[tuple[int, float], ...]

    def apply(self, dry: np.ndarray) -> np.ndarray:
        """把各条 tap 叠加到干声上，返回带反射的 wet 波形。"""
        wet = dry.copy()
        for lag, gain in self.taps:
            wet[lag:] += gain * dry[:-lag]
        return wet

    def invert(self, wet: np.ndarray) -> np.ndarray:
        """频域求逆，尽量把 wet 还原回干声信号喵。"""
        # 多补一段空白，长度要盖过稳定逆滤波器的衰减尾巴；别让录音末尾
        # 的回声绕回开头，哪怕最后几个回声被削波了也一样。
        bound = sum(abs(g) for _, g in self.taps)
        if not bound:
            return wet.copy()
        # 用几何级数的衰减速度估算尾巴长度，保证 1e-7 量级的残差被吃干净。
        tail = max(i for i, _ in self.taps) * int(np.ceil(np.log(1e-7) / np.log(bound)))
        n = next_fast_len(len(wet) + tail)
        h = np.zeros(n)
        h[0] = 1
        for k, g in self.taps:
            h[k] = g
        # 在 FFT 域做除法就是卷积的逆运算，最后截回原始长度并转 float32。
        return irfft(rfft(wet, n) / rfft(h), n)[: len(wet)].astype("float32")


def _lag(x: np.ndarray, rate: int) -> int | None:
    """在真实 cepstrum 里找最突出的周期峰值，返回延迟采样数；找不到就返回 None喵。"""
    size = rate
    n = next_fast_len(2 * size)
    hop = size // 2
    starts = np.arange(0, len(x) - size + 1, hop)
    # 最多均匀抽 40 帧就够了，帧数不够 3 个就没法做中位数统计。
    starts = starts[
        np.linspace(0, len(starts) - 1, min(40, len(starts))).round().astype(int)
    ]
    if len(starts) < 3:
        return None
    frames = np.stack([x[i : i + size] for i in starts])
    power = np.mean(frames**2, axis=1)
    # 丢掉能量低于最大值 1.5% 的静音帧，避免它们把中位数拉歪。
    frames = frames[power > max(1e-10, 0.015 * float(power.max()))]
    if len(frames) < 3:
        return None
    # 加 Hann 窗后求功率谱，只看 250~3800 Hz 的人声频段。
    spectrum = np.abs(rfft(frames * np.hanning(size), n, axis=-1)) ** 2
    freq = np.fft.rfftfreq(n, 1 / rate)
    use = (freq >= 250) & (freq <= 3800)
    # 取对数并去掉带内均值，再逆变换回倒谱域。
    log = np.log(np.maximum(spectrum, 1e-12 * spectrum.max(axis=1, keepdims=True)))
    log -= log[:, use].mean(axis=1, keepdims=True)
    cep = irfft(log * use, n, axis=-1)
    # 只搜索 28~275 ms 的延迟范围，太短像梳状滤波，太长就不是房间回声了。
    lo, hi = round(0.028 * rate), round(0.275 * rate)
    vals = cep[:, lo:hi]
    median = np.median(vals, axis=0)
    j = int(np.argmax(abs(median)))
    peak = median[j]
    # 峰值幅度要 >= 0.026 且是噪声中位数的 9 倍，并且至少 64% 的帧同号才算稳定。
    if (
        abs(peak) < max(0.026, 9 * np.median(abs(median)))
        or np.mean(vals[:, j] * np.sign(peak) > 0.012) < 0.64
    ):
        return None
    return lo + j


def _fit(wet_white: np.ndarray, taps: dict[int, float]) -> EchoPath | None:
    """用 Gauss-Seidel 式的迭代修正各 tap 增益，使逆滤波后的延迟相关最小喵。"""
    # 目标是让逆滤波信号的延迟相关尽量小；所有系数必须一起拟合，
    # 因为两个反射之间本身也会在它们的延迟差上产生相关，哼。
    for _ in range(8):
        bound = sum(abs(g) for g in taps.values())
        # 增益绝对值和 >= 0.90 时逆滤波器不稳定，直接放弃。
        if bound >= 0.90:
            return None
        path = EchoPath(tuple(sorted(taps.items())))
        dry = path.invert(wet_white) if bound else wet_white
        e = float(dry @ dry)
        # 第 i 个延迟上的修正量 = 归一化自相关。
        corrections = {i: float(dry[i:] @ dry[:-i]) / max(e, 1e-12) for i in taps}
        # 修正量全部小于 0.002 就算收敛了。
        if max(map(abs, corrections.values())) < 0.002:
            break
        for i, g in corrections.items():
            taps[i] += g
    # 收敛后仍要复查稳定性的两个上限：总和 0.90、单个 tap 0.72。
    if (
        sum(abs(g) for g in taps.values()) >= 0.90
        or max(abs(g) for g in taps.values()) >= 0.72
    ):
        return None
    return EchoPath(tuple(sorted(taps.items())))


def _whiten(x: np.ndarray, rate: int) -> np.ndarray:
    """把人声频段带通后再做一阶预加重，压平频谱以便拟合延迟喵。"""
    white = sosfilt(
        butter(3, (350, 3200), btype="bandpass", fs=rate, output="sos"), x
    ).astype("float32")
    # 一阶差分预加重，系数 0.91 是经典取值。
    white[1:] -= 0.91 * white[:-1]
    return white


def _stationary(dry: np.ndarray, path: EchoPath, rate: int) -> bool:
    """检查每条 tap 的延迟相关在整段录音里是否大致平稳，返回是否通过喵。"""
    # 一次编辑可能只改了中途的路径，中位数延迟却依旧很漂亮；
    # 逆滤波器如果在大段语音里插入了反回声，就不是这段录音的房间模型。
    z = _whiten(dry, rate)
    for lag, gain in path.taps:
        a, b = z[lag:], z[:-lag]
        step = rate
        power = []
        error = []
        # 按 1 秒一帧统计延迟相关的绝对值，能量太低的帧不算数。
        for lo in range(0, len(a), step):
            u, v = a[lo : lo + step], b[lo : lo + step]
            e = float(v @ v)
            power.append(e)
            error.append(abs(float(u @ v)) / max(1e-12, e))
        energy = np.asarray(power)
        live = energy > 0.04 * energy.max()
        # 有声帧里只要有一帧相关超过 max(0.17, 0.60 * |gain|) 就判定不平稳。
        if np.any(live & (np.asarray(error) > max(0.17, 0.60 * abs(gain)))):
            return False
    return True


def estimate_echo(x: np.ndarray, rate: int) -> EchoPath | None:
    """迭代估计整段音频中的平稳回声路径，最多找 4 条 tap；估不出来返回 None喵。"""
    # 少于 2 秒或采样率低于 8000 的音频信息不够，别为难本喵啦。
    if len(x) < 2 * rate or rate < 8000:
        return None
    dry = x
    white = None
    taps: dict[int, float] = {}
    path = None
    for _ in range(4):
        lag = _lag(dry, rate)
        if lag is None:
            break
        # 新 lag 离已有 tap 不到 4 个采样点，说明在重复找到同一条，视为失败。
        if any(abs(k - lag) < 4 for k in taps):
            return None
        taps[lag] = 0.0
        if white is None:
            white = _whiten(x, rate)
        # 在有限长度的连续片段上拟合，免得每次试逆滤波都给整段录音分配内存。
        fit = white
        if len(white) > 30 * rate:
            fit = np.concatenate(
                [
                    white[i : i + 3 * rate]
                    for i in np.linspace(0, len(white) - 3 * rate, 8).astype(int)
                ]
            )
        proposal = _fit(fit, taps)
        # 新 tap 增益不到 0.085 就当作噪声，整个估计作废。
        if proposal is None or abs(taps[lag]) < 0.085:
            return None
        dry = proposal.invert(x)
        path = proposal
    # 最后要求逆滤波后残存的信号里已经没有可检出的周期峰，而且路径平稳。
    if path is None or _lag(dry, rate) is not None or not _stationary(dry, path, rate):
        return None
    return path
