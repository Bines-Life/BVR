"""短对白测试：保留干净朗读者、把其中一位换成歌手，或者把两人的话轮错开喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures
from song_sources import FALCON, prepare
from sung_dialogue import recorded_stems

from bvr.audio import load_audio


def cases(sources, songs, fetch=False):
    """以 2mix-27 为底，构造单人、双人、回声、轮流、跨窗重复以及换入歌声/伴奏的对照喵。"""
    _, _, refs = next(
        row for row in recipes(sources, fetch, batch="26-35") if row[0] == "2mix-27"
    )
    prepare(songs, download=fetch)
    n, rate = round(2.78 * 16000), 16000
    a, b = [s[:n] for s in refs]
    yield "original", a + b, [a, b]
    yield "first-alone", a, [a]
    yield "second-alone", b, [b]
    # 同一个人加 160 ms、0.38 倍的回声，验证不会被误当成第二个人喵。
    e = a + np.pad(0.38 * a, (round(0.16 * rate), 0))[:n]
    yield "one-with-echo", e, [e]
    turns = [np.pad(a, (0, n)), np.pad(b, (n, 0))]
    yield "two-in-turns", sum(turns), turns
    # 把两条 2.78 秒的轨拼四遍，看跨多个分析窗口时身份能不能保持喵。
    longer = [np.tile(z, 4) for z in (a, b)]
    yield "across-windows", sum(longer), longer
    vx, music = recorded_stems(songs / FALCON)
    for name, s in [
        ("nightowl", load_audio(songs / "hdemucs_vocals_segment.wav").samples),
        ("falcon", vx),
        ("instrument", music),
    ]:
        # 选出的片段长度、电平都和被替换的朗读者一致，而且只按能量挑，不依赖任何模型喵。
        pos = max(
            range(0, len(s) - n + 1, rate // 10),
            key=lambda j: np.linalg.norm(s[j : j + n]),
        )
        z = s[pos : pos + n].copy()
        z *= np.linalg.norm(b) / np.linalg.norm(z)
        yield name + "-alone", z, []
        yield name + "-replaces-speaker", a + z, [a]
        yield name + "-under-two", a + b + 0.6 * z, [a, b]
        # 1.5 秒之后把 b 的结尾剪掉换成 z 的结尾，检查句尾替换的处理喵。
        cut = round(1.5 * rate)
        speech = b.copy()
        speech[cut:] = 0
        tail = z.copy()
        tail[:cut] = 0
        yield name + "-replaces-ending", a + speech + tail, [a, speech]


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
