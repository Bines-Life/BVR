"""Add a real fourth reader to a three-reader mixture that already has a spurious track."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def cases(sources, fetch):
    _, mix, refs = next(
        row for row in recipes(sources, fetch, batch="holdout") if row[0] == "3mix-17"
    )
    # Reader 1284 in row 18 differs from all three in row 17 (61, 8555, 8224).
    voice, rate = sf.read(sources / "1284-1180-0005.flac", dtype="float32")
    if rate != 16000:
        raise ValueError("Expected a 16 kHz recording")
    n = len(mix)
    for name, excerpt, delay, gain in (
        ("four-full", voice[:n], 0, 0.50),
        ("four-interject", voice[rate : 3 * rate], rate, 0.32),
    ):
        fourth = np.pad(excerpt, (delay, max(0, n - delay - len(excerpt))))[:n]
        fourth = fourth * (gain * np.linalg.norm(refs[0]) / np.linalg.norm(fourth))
        yield name, mix + fourth, [*refs, fourth]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models-dir", type=Path)
    args = p.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
