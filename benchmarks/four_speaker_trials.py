"""Independent four-reader mixtures and a five-reader counterexample from LibriMix test."""

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def cases(root, fetch=False):
    rows = {key: refs for key, _, refs in recipes(root, fetch, batch="61-70")}
    # The six rows have distinct readers within each pairing (61+62, 63+64,
    # 65+66). Row numbers, gains and timing are fixed before scoring outputs.
    for row in (61, 63, 65):
        refs = rows[f"3mix-{row}"]
        extra = rows[f"3mix-{row + 1}"]
        n = min(4 * 16000, *(len(y) for y in [*refs, *extra]))
        base = [y[:n] for y in refs]
        norm = np.linalg.norm(base[0])
        d, e = [y[:n] * (norm / np.linalg.norm(y[:n])) for y in extra[:2]]
        t = np.arange(n) / 16000
        # A one-second interjection centered in the recording with a 20 ms fade.
        gate = np.clip((0.5 - np.abs(t - n / 32000)) / 0.02, 0, 1).astype("float32")
        for label, other in (
            ("continuous", [0.8 * d]),
            ("interjection", [0.65 * d * gate]),
        ):
            targets = [*base, *other]
            yield f"{row}-{label}", sum(targets), targets
        if row == 65:
            targets = [*base, 0.8 * d, 0.65 * e]
            yield "65-fifth-reader", sum(targets), targets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
