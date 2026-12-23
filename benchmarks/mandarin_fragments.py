"""Unknown speaker count with new utterances and four speakers from the AISHELL-1 test split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from echo_scenes import align, delay, wet
from scored_dialogue import score_mixtures
from stereo_dialogue import RATE, pan, voice

# Original AISHELL-1 utterance IDs, public mirror test row offsets, file hashes.
SOURCES = (
    (
        100,
        "BAC009S0770W0199",
        "18e41a5f2fa31077c1d79cff165d933716728c46f6c9b1c8da68257f3c62bb90",
    ),
    (
        102,
        "BAC009S0770W0210",
        "9e538e8640e9c6d4ab688103172162e5bdcc2e1ad61a2bda32d9684e782837a3",
    ),
    (
        650,
        "BAC009S0913W0394",
        "110977a3ebf4a14932b9e15e5941f33c33fad71a98ee63b9a3c41ed8841411cb",
    ),
    (
        652,
        "BAC009S0913W0343",
        "6b16d975f6f07a3f562760e49622bb988841d8bf791673d06787919971f0a2fd",
    ),
    (
        2300,
        "BAC009S0906W0378",
        "09b12cd6c59f91440906592f6e4d85e7b261647d6cdb3aa0f8f53f230e3d6235",
    ),
    (
        2304,
        "BAC009S0906W0146",
        "38c1b1a4b1eee245754c17b7f8e7cadaf92d02426cc635f19ee01ef32091a180",
    ),
    (
        3600,
        "BAC009S0907W0446",
        "8168acceeca48b2567d286b4411497bb586fd39918488b785466ae086e9f84a7",
    ),
    (
        3608,
        "BAC009S0907W0444",
        "7bc27cb8f2a141dd3517cdd12a07204dc655539d937e11773e554f92dd7cb1e2",
    ),
)


def check_sources(root, fetch, sources=SOURCES):
    root.mkdir(parents=True, exist_ok=True)
    for row, name, digest in sources:
        path = root / (name + ".wav")
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not fetch:
            raise ValueError(f"missing or invalid {name}; run with --fetch first")
        query = urlencode(
            {
                "dataset": "TwinkStart/AISHELL-1",
                "config": "default",
                "split": "test",
                "offset": row,
                "length": 1,
            }
        )
        with urlopen(
            "https://datasets-server.huggingface.co/rows?" + query, timeout=30
        ) as stream:
            record = json.load(stream)["rows"][0]["row"]
        if (
            record["name"] != name
            or record["WavPath"] != f"test/{name[6:11]}/{name}.wav"
        ):
            raise ValueError(f"AISHELL-1 utterance changed: {name}")
        with urlopen(record["audio"][0]["src"], timeout=40) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"unexpected audio checksum for {name}")
        path.write_bytes(raw)


def mandarin_cases(src):
    a, aa, b, bb, c, cc, d, dd = [
        voice(src, n + ".wav", 0, g)
        for (_, n, _), g in zip(
            SOURCES,
            (0.064, 0.064, 0.051, 0.051, 0.048, 0.048, 0.054, 0.054),
            strict=True,
        )
    ]
    a, b, c, d = [x[: 4 * RATE] for x in (a, b, c, d)]

    def twice(first, second):
        return np.concatenate(
            (first, np.zeros(round(0.32 * RATE), dtype="float32"), second)
        )

    long_a, long_b = align([twice(a, aa), delay(twice(b, bb), 0.4)])
    folded = sum(align([a, delay(aa, 0.57)]))
    for name, refs in [
        ("one-echo", [wet(c, [(0.084, -0.34), (0.197, 0.21)])]),
        ("one-double-take", [folded]),
        ("two-synchronous", [a, b]),
        ("two-across-utterances", [long_a, long_b]),
        ("two-turns", [b, delay(cc, len(b) / RATE + 0.21)]),
        ("three-together", [a, delay(b, 0.25), delay(c, 0.5)]),
        ("quiet-third", [aa, delay(bb, 0.2), delay(0.38 * d[: 2 * RATE], 0.85)]),
        ("third-replaces-second", [long_a, b, delay(dd, len(b) / RATE + 0.23)]),
        ("four-in-two-pairs", [a, b, delay(c, 4.4), delay(d, 4.65)]),
    ]:
        refs = align(refs)
        yield name, sum(refs), refs
    yield "dual-mono-two", np.column_stack([long_a + long_b] * 2), [long_a, long_b]
    yield "stereo-two", pan(long_a, long_b, 0.42, -0.53), [long_a, long_b]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models-dir", type=Path)
    args = p.parse_args()
    check_sources(args.sources, args.fetch)
    score_mixtures(mandarin_cases(args.sources), args.output, args.models_dir)


if __name__ == "__main__":
    main()
