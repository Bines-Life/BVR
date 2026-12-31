"""修正已渲染说话人的残差副本，并核查孤儿 turn 的证据是否成立喵。"""

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .context import _DecomposerContext
from .sung_evidence import scores
from .types import _MusicFirstState, _SpeechCandidate


def unsupported_turn(engine: _DecomposerContext, c: _SpeechCandidate) -> bool:
    """判断一个单 clip 的匿名短 turn 是否只有音乐/音效特征、没有站得住的语音证据。"""
    r = engine.sample_rate
    # 只检查单 clip、短于阈值且没有 speaker_id 的孤立 turn。
    if (
        len(c.clips) != 1
        or c.duration >= min(0.45, engine.config.min_speaker_track_seconds)
        or c.speaker_id
    ):
        return False
    x = c.audio[round(c.start * r) : round(c.clips[0][1] * r)]
    if not len(x):
        return False
    pad = round(0.40 * r)
    raw = scores(engine, x)
    if not any(raw.values()):
        # 窗口太短时没有可靠标签，不能仅凭补零后的音乐分类删掉这句。
        return False
    speech = raw["speech"]
    # 前后各补 0.40 秒静音，模拟 VAD 实际看到的上文语境。
    padded = normalize_level(np.pad(x, (pad, pad)))
    tag = scores(engine, padded)
    # 原始和补静音后语音分都低于 0.20、音乐/歌唱分超过 0.35，且 VAD 切不出段，才判为不支持。
    return (
        speech < 0.20
        and tag["speech"] < 0.20
        and max(tag["music"], tag["singing"]) > 0.35
        and not engine._segmenter.segments(padded, r)
    )


def restore_projection(
    voice: np.ndarray, mix: np.ndarray, prior: np.ndarray, rate: int
) -> np.ndarray | None:
    """只调整 track 已经拥有的波形，绝不凭空加入未知声源；没有可靠修正时返回 `None`。"""
    if len(voice) < rate * 0.30:
        return None
    n = 512
    hop = 128
    spec = lambda z: stft(z, nperseg=n, noverlap=n - hop)[2]
    v, m, z = map(spec, (voice, mix, prior))
    power = abs(z) ** 2
    update = np.zeros_like(z)
    # 按 32 帧一段、6 个频带分别拟合增益；每个频带里用两组交错时间帧独立估计。
    for lo in range(0, z.shape[1], 32):
        sl = slice(lo, lo + 32)
        for a, b in [(2, 10), (10, 23), (23, 48), (48, 96), (96, 174), (174, 257)]:
            zs = z[a:b, sl]
            vs = v[a:b, sl]
            ms = m[a:b, sl]
            pw = power[a:b, sl]
            if pw.size == 0 or np.sum(pw) < 1e-6:
                continue
            gains = []
            for k in range(2):
                c = zs[:, k::2]
                p = float(pw[:, k::2].sum())
                target = vs[:, k::2]
                original = ms[:, k::2]
                cross = float(np.vdot(c, target).real)
                verify = float(np.vdot(c, original).real)
                if (
                    p < 1e-9
                    or cross < 0.90 * np.sqrt(p * np.vdot(target, target).real)
                    or verify < 0.35 * np.sqrt(p * np.vdot(original, original).real)
                ):
                    break
                g = cross / p
                h = verify / p
                # g 和 h 必须落在 1 的同一侧，否则说明两个参考给出的方向矛盾。
                if (g - 1) * (h - 1) <= 0:
                    break
                gains.append(np.sign(g - 1) * min(abs(g - 1), abs(h - 1)))
            # 两组估计必须一致且同号，修正量再截到 [-0.45, 0.55]，太小的不写入。
            if (
                len(gains) != 2
                or abs(gains[0] - gains[1]) > 0.18
                or gains[0] * gains[1] <= 0
            ):
                continue
            correction = float(np.clip(np.mean(gains), -0.45, 0.55))
            if abs(correction) > 0.065:
                update[a:b, sl] = zs * correction
    change = istft(update, nperseg=n, noverlap=n - hop)[1][: len(prior)].astype(
        "float32"
    )
    # 修正后的整体变化太小就算没改，避免拿噪声糊弄输出。
    if np.linalg.norm(change) < 0.028 * np.linalg.norm(prior):
        return None
    # 保留原始支撑域：静音处和两端 clip 边界都严格置零。
    change[prior == 0] = 0
    return change


def calibrated(
    engine: _DecomposerContext,
    state: _MusicFirstState,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
) -> tuple[list[_SpeechCandidate], list[tuple[float, float]]]:
    """对孤立说话人的 clip 做残差投影校正，返回校正后的 tracks 与被改动的区间。"""
    rate = engine.sample_rate
    out = []
    spans = []
    for i, t in enumerate(tracks):
        signal = None
        # 逐 clip 检查：太短或和已知歌唱区间重叠的跳过。
        for s, e, _ in t.clips:
            if e - s < 0.45 or any(
                s < b and a < e for a, b in state.vocal_music_intervals
            ):
                continue
            sl = slice(round(s * rate), round(e * rate))
            old = t.audio[sl]
            other = sum(
                (q.audio[sl] for j, q in enumerate(tracks) if j != i),
                start=np.zeros_like(old),
            )
            # 只在其他说话人几乎不重叠（<= 8% 能量）时校正，避免把别人的声音算进来。
            voice = state.vocals_scaled[sl] - other
            if (
                np.linalg.norm(other) > 0.08 * np.linalg.norm(old)
                or len(old) < rate * 0.3
            ):
                continue
            # 语音分低于 0.70 的片段不参与校正。
            if scores(engine, old)["speech"] < 0.70:
                continue
            delta = restore_projection(voice, mix[sl] - other, old, rate)
            if delta is None:
                continue
            # 第一次命中才复制波形，没改动的 track 原样返回，省一次拷贝。
            if signal is None:
                signal = t.audio.copy()
            signal[sl] += delta
            spans.append((s, e))
        out.append(
            replace(
                t, audio=signal, origins=(*t.origins, "soundtrack:residual_projection")
            )
            if signal is not None
            else t
        )
    return out, spans
