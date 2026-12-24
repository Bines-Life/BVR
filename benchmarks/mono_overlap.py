"""未知人数的单声道对话测试：每个人的输出都要打分，漏掉的输出也要算进去喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scored_dialogue import score_mixtures
from stereo_dialogue import E1, E2, E3, H1, H2, H3, L1, L2, L3, RATE, cases, voice
from stereo_sources import verify


def scenes(src):
    """把立体声场景混成单声道，再补上三人组场景，产出 (名字, 混音, 参考轨) 喵。"""
    for name, stereo, refs in cases(src):
        # 两个特殊场景不适合单声道，直接跳过喵。
        if name in ("single-moving", "dual-mono"):
            continue
        yield name, stereo.mean(axis=1, dtype=np.float64).astype("float32"), refs
    # 三组固定三人素材，按递减增益混音并截到 8 秒以内，多出来的尾部补零喵。
    for name, names in [
        ("three-libri", (L1, L2, L3)),
        ("three-heldout", (H1, H2, H3)),
        ("three-short", (E1, E2, E3)),
    ]:
        refs = [
            voice(src, n, 0, level)
            for n, level in zip(names, (0.055, 0.047, 0.042), strict=True)
        ]
        n = min(8 * RATE, max(map(len, refs)))
        # 长度不足 n 的轨尾部补零，方便直接求和喵。
        refs = [np.pad(x[:n], (0, max(0, n - len(x)))) for x in refs]
        yield name, sum(refs), refs


def holdout_scenes(src):
    """留出场景：独立素材的重叠、错开三人、交替说话和带真实反射的单人录音喵。"""
    a, b, c = [
        voice(src, name, 0, gain)
        for name, gain in (
            ("260-123440-0006.flac", 0.065),
            ("1580-141083-0051.flac", 0.048),
            ("4446-2273-0017.flac", 0.055),
        )
    ]
    for name, parts, times in [
        ("fresh-overlap", (a, b), (0, 0.25)),
        ("fresh-staggered-three", (a, b, c), (0, 0.6, 1.2)),
        ("fresh-alternating", (a, b), (0, len(a) / RATE + 0.25)),
    ]:
        # 每条轨往后延迟 times 里的秒数，再对齐到最长一条的长度喵。
        delayed = [
            np.pad(x, (round(t * RATE), 0)) for t, x in zip(times, parts, strict=True)
        ]
        n = max(map(len, delayed))
        refs = [np.pad(x, (0, n - len(x))) for x in delayed]
        yield name, sum(refs), refs
    # 单人多抽头反射：0.04/0.11/0.23 秒三个延迟，增益分别为 0.32/-0.16/0.21 喵。
    room = np.pad(c, (0, round(0.23 * RATE)))
    for t, g in [(0.04, 0.32), (0.11, -0.16), (0.23, 0.21)]:
        i = round(t * RATE)
        room[i : i + len(c)] += g * c
    yield "fresh-single-reflections", room, [room]


def main():
    """校验素材后按是否留出选择场景集合并跑打分喵。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument(
        "--holdout",
        action="store_true",
        help="use four separate mixtures of unseen utterances",
    )
    args = p.parse_args()
    verify(args.sources, mono_holdout=args.holdout)
    score_mixtures(
        (holdout_scenes if args.holdout else scenes)(args.sources),
        args.output,
        args.models_dir,
    )


if __name__ == "__main__":
    main()
