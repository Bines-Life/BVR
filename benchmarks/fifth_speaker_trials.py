"""Matched four- and five-person mixtures: keep the original four utterances fixed."""

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scipy.signal import butter, sosfiltfilt
from scored_dialogue import score_mixtures


def cases(root, fetch=False, *, bands=False, held_out=False):
    rows = {k: refs for k, _, refs in recipes(root, fetch, batch="61-70")}
    for row, extra in (
        ((68, 69), (70, 61)) if held_out else ((61, 62), (63, 64), (65, 66))
    ):
        base = rows[f"3mix-{row}"]
        # The two new readers in each next row are distinct from all three here.
        d, e, sixth = rows[f"3mix-{extra}"]
        n = min(4 * 16000, len(base[0]), len(d), len(e))
        a, b, c = [y[:n] for y in base]
        scale = np.linalg.norm(a)
        d, e = [y[:n] * (scale / np.linalg.norm(y[:n])) for y in (d, e)]
        t = np.arange(n) / 16000
        center = n / 32000
        brief = np.clip((0.5 - abs(t - center)) / 0.02, 0, 1).astype("float32")
        swap = np.clip((t - center) / 0.02, 0, 1).astype("float32")
        if held_out:
            sixth = sixth[:n] * (scale / np.linalg.norm(sixth[:n]))
            for label, others in (
                ("four", [0.8 * d]),
                ("fifth", [0.8 * d, 0.65 * e]),
                ("sixth-brief", [0.8 * d, 0.65 * e, 0.65 * brief * sixth]),
                ("sixth", [0.8 * d, 0.65 * e, 0.65 * sixth]),
            ):
                refs = [a, b, c, *others]
                yield f"{row}-{label}", sum(refs), refs
            continue
        if bands:
            highpass = butter(6, 4000, fs=16000, btype="highpass", output="sos")
            for label, addition in (("own-sibilants", d), ("high-fifth", e)):
                high = sosfiltfilt(highpass, addition).astype("float32")
                high *= 0.35 * scale / np.linalg.norm(high)
                refs = (
                    [a, b, c, 0.8 * d + high]
                    if label == "own-sibilants"
                    else [a, b, c, 0.8 * d, high]
                )
                yield f"{row}-{label}", sum(refs), refs
            continue
        for label, refs in (
            ("four", [a, b, c, 0.8 * d]),
            ("four-emphasis", [a, b, c, 0.8 * d * (1 + 0.5 * brief)]),
            ("fifth", [a, b, c, 0.8 * d, 0.65 * e]),
            ("fifth-quiet", [a, b, c, 0.8 * d, 0.25 * e]),
            ("fifth-brief", [a, b, c, 0.8 * d, 0.65 * brief * e]),
            ("fifth-takes-over", [a, b, c, 0.8 * d * (1 - swap), 0.8 * swap * e]),
        ):
            yield f"{row}-{label}", sum(refs), refs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--held-out",
        action="store_true",
        help="disjoint reader pairings, including a real sixth voice",
    )
    mode.add_argument(
        "--band-controls",
        action="store_true",
        help="compare upper-band speech from the same reader and from a fifth reader",
    )
    p.add_argument("--refine-crowded-speech", action="store_true")
    args = p.parse_args()
    score_mixtures(
        cases(
            args.sources, args.fetch, bands=args.band_controls, held_out=args.held_out
        ),
        args.output,
        args.models_dir,
        refine_crowded_speech=args.refine_crowded_speech,
    )
