"""Fixed, reader-disjoint stress test: stop the recording during a natural return."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures


def first_return(refs, rate=16000):
    """Use only clean activity to choose the cut, before running either separator."""
    width = round(0.02 * rate)
    n = len(refs[0]) // width
    data = np.stack(refs)[:, : n * width].reshape(len(refs), n, width)
    power = (data * data).mean(axis=2)
    on = power > np.maximum(10 ** (-55 / 10), power.max(axis=1, keepdims=True) * 0.001)
    # First 100 ms voiced after at least 360 ms of quiet. The returning
    # person has earlier speech, and a different reader is still audible.
    for j in range(120, min(n - 4, 400)):
        for i, row in enumerate(on):
            if (
                row[: j - 18].sum() >= 40
                and not row[j - 18 : j].any()
                and row[j : j + 5].all()
                and (on[:, j : j + 5].sum(axis=0) >= 2).sum() >= 3
            ):
                return (j + 5) * width
    return None


def cases(sources, fetch=False):
    # Compare against the three people in the diagnosed Libri3Mix row 19.
    scenes = list(recipes(sources, fetch, batch="26-35"))
    rows = {}
    for count in (2, 3):
        with (sources / f"libri{count}mix_test-clean.csv").open(newline="") as f:
            rows[count] = list(csv.DictReader(f))
    excluded = {s.split("-")[0] for s in rows[3][18]["mixture_ID"].split("_")}
    for name, mix, refs in scenes:
        count = len(refs)
        if count == 1:
            continue
        num = int(name.split("-")[1])
        readers = {
            s.split("-")[0] for s in rows[count][num - 1]["mixture_ID"].split("_")
        }
        if excluded & readers:
            continue
        end = first_return(refs)
        if end:
            yield name, mix[:end], [s[:end] for s in refs]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
