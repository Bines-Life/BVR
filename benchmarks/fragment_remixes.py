"""Distinguish one fragmented reader from another reader joining or taking over a turn."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def cases(sources: Path, fetch: bool = False):
    rows = {name: refs for name, _, refs in recipes(sources, fetch, batch="56-60")}
    a, b = rows["2mix-57"]  # 5142, 1995

    # Two different readers (4992, 8555), neither in the original mix.
    def match(y):
        n = min(len(a), len(y))
        out = np.zeros_like(a)
        out[:n] = y[:n]
        return out * (np.linalg.norm(a) / np.linalg.norm(out))

    c, d = map(match, rows["2mix-59"])
    rate = 16000
    t = np.arange(len(a)) / rate
    # Fade only the cut edges, keeping clean source references for scoring.
    gate = np.clip((t - t[-1] / 2) / 0.02, 0, 1).astype("float32")
    brief = (np.clip((t - 1.1) / 0.02, 0, 1) * np.clip((2.0 - t) / 0.02, 0, 1)).astype(
        "float32"
    )
    for name, refs in (
        ("original", [a, b]),
        ("quieter-a", [0.70 * a, b]),
        ("quieter-b", [a, 0.70 * b]),
        ("later-b", [a, np.pad(b, (rate // 6, 0))[: len(a)]]),
        ("one-reader-returns", [a * (1 - brief), b]),
        ("third-takes-over", [a * (1 - gate), b, c * gate]),
        ("third-interjects", [a, b, 0.55 * c * brief]),
        ("three-throughout", [a, b, 0.65 * c]),
        ("four-throughout", [a, b, 0.75 * c, 0.7 * d]),
        ("fourth-interjects", [a, b, 0.70 * c, 0.55 * d * brief]),
        ("one-speaker", [a]),
    ):
        yield name, sum(refs), refs


def triplet_cases(sources: Path, fetch: bool = False):
    rows = {name: refs for name, _, refs in recipes(sources, fetch, batch="36-45")}
    a, b, c = rows["3mix-41"]  # 6930, 7729, 7127
    raw = rows["3mix-42"][0]  # 4992, not one of the above.
    extra = np.zeros_like(a)
    n = min(len(extra), len(raw))
    extra[:n] = raw[:n]
    extra *= np.linalg.norm(a) / np.linalg.norm(extra)
    t = np.arange(len(a)) / 16000
    change = np.clip((t - t[-1] / 2) / 0.02, 0, 1).astype("float32")
    word = (np.clip((t - 1.2) / 0.02, 0, 1) * np.clip((2.2 - t) / 0.02, 0, 1)).astype(
        "float32"
    )
    for name, refs in (
        ("three-fragmented", [a, b, c]),
        ("three-quieter", [0.75 * a, b, c]),
        ("four-full", [a, b, c, 0.8 * extra]),
        ("four-short", [a, b, c, 0.65 * word * extra]),
        ("fourth-takes-over", [a * (1 - change), b, c, change * extra]),
        ("four-quiet", [a, b, c, 0.25 * extra]),
    ):
        yield name, sum(refs), refs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--triplets",
        action="store_true",
        help="include a fourth reader beside fragmented three-person dialogue",
    )
    args = p.parse_args()
    generator = triplet_cases if args.triplets else cases
    score_mixtures(generator(args.sources, args.fetch), args.output, args.models_dir)
