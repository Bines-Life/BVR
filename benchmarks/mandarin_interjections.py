"""两个预留的普通话词，叠在各自独立的中文卡拉 OK 上，并配同结构的对照喵。"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from mandarin_fragments import check_sources
from mandarin_soundtracks import MIR, RATE, _read, _utterance, active, score

# 词窗边界冻结在原始未裁剪录音上，不跟 BVR 的转写走。
# 每项依次是：英文标签、中文词、词句 ID、前文提示句 ID、起止秒、演唱录音名、sha256。
WORDS = (
    (
        "research",
        "研究",
        "BAC009S0908W0151",
        "BAC009S0908W0179",
        2.43,
        3.06,
        "yifen_1_01",
        "68b609ebd43d116efffb98d63033cb1e69ce798d1dd9063fb0aff87667c2a578",
    ),
    (
        "innovate",
        "创新",
        "BAC009S0904W0265",
        "BAC009S0904W0271",
        0.40,
        0.82,
        "davidson_1_01",
        "c00a418653cde8133df7b92593b9791a48b9530705756a88d27de2025708fc2f",
    ),
)
SOURCES = (
    (
        3100,
        "BAC009S0908W0151",
        "60977c71fac2256f41772defe2c79460fc06a146c6eab22050f780f5e0f5ebb2",
    ),
    (
        3101,
        "BAC009S0908W0179",
        "182daaea6fb16668c44a8a6242a59c28ab4bb8751d3c767a29b79e6e1d189960",
    ),
    (
        6900,
        "BAC009S0904W0265",
        "0b9639305879538d790137b1c66e2ba9bfcb79a358937e1e52a969f1edf99c18",
    ),
    (
        6901,
        "BAC009S0904W0271",
        "c58ed56596dedc744846c8a4c6437dec66a3e60bd451ce9ed75dca2656fd74aa",
    ),
)


def word_cases(root, fetch=False, *, words=WORDS, sources=SOURCES):
    """逐个预留词造用例：yield 名称、三条参考音轨、词起点和同时发声帧号喵。"""
    check_sources(root, fetch, sources)
    # 各轨按 RMS 归一到同一量级，混音本来就该这么干，才不是偷懒呢。
    rms = lambda x: max(1.0e-8, np.sqrt(np.mean(x * x)))
    for name, _, utterance, cue, lo, hi, singer, digest in words:
        path = root / (singer + ".wav")
        # 唱段录音按需下载，下载前后都要过一遍 sha256。
        if not path.exists() and fetch:
            with urlopen(MIR + path.name, timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"changed recording: {singer}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong recording: {path}")
        accompaniment, singing = _read(path).T
        support = _utterance(root / (cue + ".wav"))[: 5 * RATE]
        word = _read(root / (utterance + ".wav"))[
            round(lo * RATE) : round(hi * RATE)
        ].copy()
        # 词窗两端各做 8 ms 淡入淡出，免得切口变成一声咔哒。
        ramp = np.linspace(0, 1, round(0.008 * RATE))
        word[: len(ramp)] *= ramp
        word[-len(ramp) :] *= ramp[::-1]
        # 起点只由歌手决定：歌曲前两秒先立住歌声，打分窗口里两个人必须同时发声。
        mask = active(word)
        frames = len(mask)
        k = max(
            range(2 * RATE, len(singing) - len(word) - RATE, RATE // 10),
            key=lambda k: np.sum(active(singing[k : k + frames]) & mask),
        )
        ix = np.flatnonzero(active(singing[k : k + frames]) & mask)
        # 同时发声不足 0.12 秒就说明位置选歪了，直接报错。
        if len(ix) < 0.12 * RATE:
            raise ValueError("too little simultaneous voicing")
        # 前面垫 5 秒提示句，再空 0.5 秒，然后才是正片。
        lead = len(support) + RATE // 2
        start = lead + k
        refs = np.zeros((3, lead + len(singing) + RATE // 2), np.float32)
        # 三轨电平：对白 0.055、歌声 0.055、伴奏 0.040，前者略高是有意的。
        refs[0, : len(support)] = support * (0.055 / rms(support))
        refs[0, start : start + len(word)] = word * (0.055 / rms(word[ix]))
        refs[1, lead : lead + len(singing)] = singing * (0.055 / rms(singing[k + ix]))
        refs[2, lead : lead + len(singing)] = accompaniment * (
            0.040 / rms(accompaniment[k + ix])
        )
        yield name, refs, start, ix
        # 对照：词说完之后把说话人清空，只留歌声和伴奏。
        control = refs.copy()
        control[0, start:] = 0
        yield name + "-control", control, start, ix


def main():
    """命令行入口：逐条用例跑 `decompose`，把打分结果写进 `scores.json` 喵。"""
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, refs, start, ix in word_cases(args.sources, args.fetch):
        dest = args.output / name
        engine.decompose((refs.sum(0), RATE), dest)
        rows[name] = score(dest, refs, start, ix)
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
