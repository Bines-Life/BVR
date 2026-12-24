"""拿被剪断的音节对比静音、新读者和真实音乐声，考验边界判断喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures
from song_sources import prepare

from bvr.audio import load_audio


def cases(sources, songs, fetch):
    """以 3mix-19 为底，造出末尾缺音节、补静音、换人、快存、回声等边界用例喵。"""
    _, mix, refs = next(
        row for row in recipes(sources, fetch, batch="holdout") if row[0] == "3mix-19"
    )
    prepare(songs, download=fetch)
    rate, n = 16000, len(mix)
    # 读者 7021 在 EOF 前停了一下又说了下一个音节，3.48 秒就是要切的地方喵。
    a, b, c = refs
    start = round(3.48 * rate)
    # 把 a 的 3.48 秒之后全部切掉，得到“没有最后一个音节”的版本。
    cut = a.copy()
    cut[start:] = 0
    yield "original", mix, refs
    yield "without-last-syllable", cut + b + c, [cut, b, c]
    # 末尾补 1 秒静音：听起来一样，但时间轴拉长了喵。
    padded = [np.pad(s, (0, rate)) for s in refs]
    yield "followed-by-silence", sum(padded), padded
    # 把被切掉的那段挪到开头前面，看成“从句中音节开始”的录音。
    leading = [
        np.concatenate([s[start:], np.zeros(rate // 2, dtype=s.dtype), s[:start]])
        for s in refs
    ]
    yield "begins-on-syllable", sum(leading), leading
    # 中间插半秒静音后把开头 2 秒再抄一遍，制造一次句中“返回”喵。
    interior = [
        np.concatenate([s, np.zeros(rate // 2, dtype=s.dtype), s[: 2 * rate]])
        for s in refs
    ]
    yield "interior-return", sum(interior), interior
    yield "same-reader-alone", a, [a]
    # 同一读者自己的 180 ms 延迟回声，0.35 倍幅度喵。
    echo = a + np.pad(0.35 * a, (round(0.18 * rate), 0))[:n]
    yield "one-reader-echo", echo, [echo]
    # 三人依次说话，每个人往后再错开 n 个采样，形成首尾相接喵。
    turns = [np.pad(s, (i * n, (2 - i) * n)) for i, s in enumerate(refs)]
    yield "three-in-turns", sum(turns), turns
    other, sr = sf.read(sources / "1284-1180-0005.flac", dtype="float32")
    assert sr == rate
    for name, source in [
        ("fourth-reader", other),
        *[
            (
                label,
                load_audio(
                    songs / f"hdemucs_{stem}_segment.wav", target_rate=rate
                ).samples,
            )
            for label, stem in (("singer", "vocals"), ("instrument", "other"))
        ],
    ]:
        length = n - start
        # 在真实摘录里挑能量最强的片段填这段空缺，只按能量挑，不借助 ASR 或说话人标签喵。
        pos = max(
            range(0, len(source) - length + 1, rate // 50),
            key=lambda j: np.linalg.norm(source[j : j + length]),
        )
        z = source[pos : pos + length].copy()
        # 前 64 个采样做极短淡入，避免硬切产生爆音喵。
        z[:64] *= np.linspace(0, 1, 64)
        z *= np.linalg.norm(a[start:]) / np.linalg.norm(z)
        extra = np.pad(z, (start, 0))
        spoken = [cut, b, c]
        # 只有第四个真人读者才把 extra 当成额外参考轨；歌手/乐器只是干扰源喵。
        yield (
            "instead-" + name,
            sum(spoken) + extra,
            [*spoken, extra] if name == "fourth-reader" else spoken,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sources", "songs", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    score_mixtures(
        cases(args.sources, args.songs, args.fetch), args.output, args.models_dir
    )
