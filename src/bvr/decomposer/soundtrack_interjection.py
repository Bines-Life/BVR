"""借助输出窗口之外的上下文，找回演唱区段里夹着的短促对白喵。"""

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..errors import BvrError
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .interjection_identity import keep_reader_bursts
from .soundtrack_cues import Cue
from .sung_evidence import correlation
from .types import _SpeechCandidate

# 写入候选来源的标签，表示这段音频是演唱区里捞回的短插话喵。
ORIGIN = "soundtrack:short_interjection"


def _view(separator, source, cue, flank, width, second):
    """在一个分离器上用配音 cue 当参考，返回中心窗口的估计波形；证据不足时返回 `None`喵。"""
    # 两个分离器用不同的波形偏移和电平，而且两个 cue 都不能被抄进被打分的中心区，
    # 哪怕原始中心区是静音也不行喵。
    offset = round(0.37 * len(cue)) if second else 0
    ref = np.resize(cue, len(source) + offset)[offset:]
    # 把中心区清零，两侧只留参考，让分离器靠两侧的提示决定中心区该输出什么。
    ref[flank : flank + width] = 0
    taper = max(1, flank // 30)
    ref[flank - taper : flank] *= np.linspace(1, 0, taper)
    ref[-flank : -flank + taper] *= np.linspace(0, 1, taper)
    ref *= min(
        6,
        (1.4 if second else 0.9)
        * np.linalg.norm(source)
        / max(1e-8, np.linalg.norm(ref)),
    )
    outputs = separator.separate(source + ref)
    if outputs is None or len(outputs) < 2:
        return None
    ranks = np.array(
        [
            [correlation(x[:flank], ref[:flank]), correlation(x[-flank:], ref[-flank:])]
            for x in outputs
        ]
    )
    support = ranks.min(axis=1)  # 两侧都得指向同一个输出通道才算数喵。
    best = int(support.argmax())
    # 赢家绝对支持度要超过 0.55，且要比第二名高出 0.08 以上。
    if support[best] <= 0.55 or support[best] - np.delete(support, best).max() < 0.08:
        return None
    return outputs[best][flank : flank + width]


def _proposal(engine, voice, cue, lo, hi, ref_lo, ref_hi):
    """在 `[lo, hi)` 上以半窗步长滑窗提取短插话，返回用 Hann 窗加权叠加后的估计波形喵。"""
    r = engine.sample_rate
    hop = round(0.020 * r)
    # 中心窗宽 45 帧（约 0.9 秒），两侧各留 1.05 秒上下文。
    width, flank = 45 * hop, round(1.05 * r)
    step = width // 2
    taper = np.hanning(width).astype("float32")
    y = np.zeros(hi - lo, "float32")
    scale = np.zeros_like(y)
    for start in range(lo - step, hi, step):
        left, right = start - flank, start + width + flank
        # 窗口的输入范围与参考 cue 区间重叠时跳过，避免把 cue 自身内容抄进来喵。
        if left < ref_hi and right > ref_lo:
            continue
        source = np.pad(
            voice[max(0, left) : min(len(voice), right)],
            (max(0, -left), max(0, right - len(voice))),
        )
        center = source[flank : flank + width].reshape(-1, hop)
        if not np.any(center):
            continue
        a = _view(engine._pair_separator, source, cue, flank, width, False)
        b = (
            _view(engine._wideband, source, cue, flank, width, True)
            if a is not None
            else None
        )
        win = slice(max(0, lo - start), min(width, hi - start))
        dest = slice(max(0, start - lo), min(hi - lo, start + width - lo))
        scale[dest] += taper[win]
        if a is None or b is None:
            continue
        a, b = a.reshape(-1, hop), b.reshape(-1, hop)
        norms = lambda x: np.linalg.norm(x, axis=1)
        na, nb, nv = map(norms, (a, b, center))
        # 两个分离器逐帧同相、且都不算太弱，并且原始 center 帧本身也得有声喵。
        agree = (a * b).sum(1) > 0.66 * na * nb
        present = (np.minimum(na, nb) > 0.13 * nv) & (nv > 1.0e-7)
        supported = maximum_filter1d((agree & present).astype(float), 3) * (nv > 1.0e-7)
        mid = ((a + b) * 0.5 * supported[:, None]).ravel()
        y[dest] += (mid * taper)[win]
    # 按实际累加到的窗权重归一化，边界处权重偏小也能还原电平喵。
    return y / np.maximum(scale, 1.0e-6)


def _bursts(y, mix, rate):
    """把强爆发点扩张到它较弱的辅音部分，返回若干 `(起, 止)` 秒级区间；持续性的活动会被拒掉喵。"""
    hop = round(0.020 * rate)

    def frames(z):
        """按 hop 长度分帧，尾部不足一帧补零喵。"""
        return np.pad(z, (0, -len(z) % hop)).reshape(-1, hop)

    a, x = frames(y), frames(mix)
    ny, nx = np.linalg.norm(a, axis=1), np.linalg.norm(x, axis=1)
    loud = max(1.0e-7, nx.max())
    # seed 是既响亮又与混合同相的帧，weak 只要有一点能量就算，用来把辅音带进来。
    seed = (ny > np.maximum(0.22 * nx, 0.05 * loud)) & ((a * x).sum(1) > 0.15 * ny * nx)
    weak = ny > np.maximum(0.065 * nx, 0.015 * loud)
    edges = np.flatnonzero(np.diff(np.r_[False, maximum_filter1d(weak, 3), False]))
    spans = []
    for left, right in zip(edges[::2], edges[1::2], strict=True):
        # 超过 40 帧（0.8 秒）的算持续活动不要；帧内至少 4 个 seed 帧才算真的爆发喵。
        if right - left <= 40 and np.count_nonzero(seed[left:right]) >= 4:
            spans.append((left * hop / rate, min(len(y), right * hop) / rate))
    return spans


def recover_interjection(
    engine: _DecomposerContext,
    mix: np.ndarray,
    voice: np.ndarray,
    cues: list[Cue],
    tracks: list[_SpeechCandidate],
    lo: int,
    hi: int,
) -> tuple[int, np.ndarray, list[tuple[float, float]]] | None:
    """在演唱窗口里按附近 cue 捞回短插话，返回 `(owner, 波形, 保留区间)`，没捞到返回 `None`喵。"""
    r = engine.sample_rate
    # 只在单条对白轨、窗口够长（≥1.3 秒）且两个分离器都在时才尝试。
    if (
        len(tracks) != 1
        or hi - lo < 1.3 * r
        or engine._pair_separator is None
        or engine._wideband is None
    ):
        return None
    eligible = [c for c in cues if 0 <= max(lo - c.hi, c.lo - hi) <= 12 * r]
    if not eligible:
        return None
    # 优先取最长（最多 5 秒）且离窗口不超过 12 秒的 cue 当参考喵。
    c = max(eligible, key=lambda c: min(5 * r, c.hi - c.lo))
    stop = min(c.hi, c.lo + 5 * r)
    cue = tracks[c.owner].audio[c.lo : stop]
    try:
        y = _proposal(engine, voice, cue, lo, hi, c.lo, stop)
    except (BvrError, RuntimeError, ValueError, OSError):
        return None
    spans = _bursts(y, mix[lo:hi], r)
    if not spans:
        return None
    part = _fade_regions(y, r, spans, fade_ms=engine.config.fade_ms)
    # 再过一道身份复核，只留下确实是这个说话人的爆发段喵。
    kept = keep_reader_bursts(engine, part, spans, [cue])
    return (c.owner, part, kept) if kept else None


def transfer_interjection(track, song, part, lo, hi, spans, rate):
    """把插话从 `song` 搬到对应对白轨上，返回 `(更新后的轨道, 新增的秒级区间)`喵。"""
    intervals = [(lo / rate + a, lo / rate + b) for a, b in spans]
    audio = track.audio.copy()
    # 加性搬运：轨道加、song 减，保证两者之和不变。
    audio[lo:hi] += part
    song[lo:hi] -= part
    return replace(
        track,
        audio=audio,
        clips=tuple(sorted((*track.clips, *((a, b, 0.85) for a, b in intervals)))),
        origins=tuple(dict.fromkeys((*track.origins, ORIGIN))),
    ), intervals
