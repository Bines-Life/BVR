"""Unknown-count, single-channel dialogue: score each speaker including missing outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from stereo_dialogue import E1, E2, E3, H1, H2, H3, L1, L2, L3, RATE, cases, run, voice
from stereo_sources import verify

from bvr import Decomposer, DecompositionConfig


def scenes(src):
    for name, stereo, refs in cases(src):
        if name in ("single-moving", "dual-mono"):
            continue
        yield name, stereo.mean(axis=1, dtype=np.float64).astype("float32"), refs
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
        refs = [np.pad(x[:n], (0, max(0, n - len(x)))) for x in refs]
        yield name, sum(refs), refs


def holdout_scenes(src):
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
        delayed = [
            np.pad(x, (round(t * RATE), 0)) for t, x in zip(times, parts, strict=True)
        ]
        n = max(map(len, delayed))
        refs = [np.pad(x, (0, n - len(x))) for x in delayed]
        yield name, sum(refs), refs
    room = np.pad(c, (0, round(0.23 * RATE)))
    for t, g in [(0.04, 0.32), (0.11, -0.16), (0.23, 0.21)]:
        i = round(t * RATE)
        room[i : i + len(c)] += g * c
    yield "fresh-single-reflections", room, [room]


def main():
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
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        p.error("use an empty output directory")
    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=args.models_dir,
    )
    report = {}
    for name, mix, refs in (holdout_scenes if args.holdout else scenes)(args.sources):
        d = out / name
        d.mkdir()
        scale = min(1.0, 0.85 / np.abs(mix).max())
        mix = (scale * mix).astype("float32")
        refs = [scale * r for r in refs]
        for stem, x in [
            ("mix", mix),
            *[(f"speech_{i + 1}", r) for i, r in enumerate(refs)],
        ]:
            sf.write(d / (stem + ".wav"), x, RATE, subtype="FLOAT")
        report[name] = {"expected": len(refs), **run(e, mix, d / "project", refs)}
        print(name, report[name], flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
