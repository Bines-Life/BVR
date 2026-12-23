"""Matched endings: the singer continues, a reader answers, or only the band plays."""

from pathlib import Path

import numpy as np
from mandarin_fragments import check_sources
from mandarin_interjections import SOURCES, WORDS, word_cases
from mandarin_soundtracks import RATE, _read


def endings(root: Path):
    check_sources(root, False, SOURCES)
    # Cut the first syllable of each reserved word from the original recording.
    readers = [
        _read(root / (row[2] + ".wav"))[round(a * RATE) : round(b * RATE)].copy()
        for row, (a, b) in zip(WORDS, [(2.45, 2.72), (0.40, 0.66)], strict=True)
    ]
    for name, refs, _, _ in word_cases(root):
        if not name.endswith("control"):
            continue
        who = int(name.startswith("innovate"))
        end = np.flatnonzero(abs(refs[1]) > 0.0001)[-1] + 1
        lo = end - round(0.47 * RATE)
        hi = lo + len(readers[who])
        sl = slice(lo, hi)
        yield name + "-continued", refs, lo, hi
        for label, q in [
            ("return", readers[who]),
            ("new", readers[1 - who]),
            ("band", np.zeros_like(readers[who])),
        ]:
            test = refs.copy()
            test[1, lo:] = 0
            q = q.copy()
            ramp = np.linspace(0, 1, round(0.008 * RATE))
            q[: len(ramp)] *= ramp
            q[-len(ramp) :] *= ramp[::-1]
            if np.any(q):
                q *= np.sqrt(np.mean(refs[1, sl] ** 2) / np.mean(q * q))
            test[0, lo : lo + len(q)] = q
            yield name + "-" + label, test, lo, lo + len(q)


def main():
    import argparse
    import json

    from mandarin_soundtracks import score

    from bvr import Decomposer, DecompositionConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("use an empty output directory")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, refs, start, end in endings(args.sources):
        dest = args.output / name
        tl = engine.decompose((refs.sum(0), RATE), dest)
        rows[name] = score(dest, refs, start, np.arange(end - start))
        rows[name]["sung_tails"] = tl.metadata["soundtrack_sung_tails"]
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
