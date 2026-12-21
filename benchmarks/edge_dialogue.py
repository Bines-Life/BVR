"""Compare a clipped syllable with silence, a new reader and real musical sounds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures
from song_sources import prepare

from bvr.audio import load_audio


def cases(sources, songs, fetch):
    _, mix, refs = next(
        row for row in recipes(sources, fetch, batch="holdout") if row[0] == "3mix-19"
    )
    prepare(songs, download=fetch)
    rate, n = 16000, len(mix)
    # Reader 7021 starts another syllable after a pause just before EOF.
    a, b, c = refs
    start = round(3.48 * rate)
    cut = a.copy()
    cut[start:] = 0
    yield "original", mix, refs
    yield "without-last-syllable", cut + b + c, [cut, b, c]
    padded = [np.pad(s, (0, rate)) for s in refs]
    yield "followed-by-silence", sum(padded), padded
    leading = [
        np.concatenate([s[start:], np.zeros(rate // 2, dtype=s.dtype), s[:start]])
        for s in refs
    ]
    yield "begins-on-syllable", sum(leading), leading
    interior = [
        np.concatenate([s, np.zeros(rate // 2, dtype=s.dtype), s[: 2 * rate]])
        for s in refs
    ]
    yield "interior-return", sum(interior), interior
    yield "same-reader-alone", a, [a]
    echo = a + np.pad(0.35 * a, (round(0.18 * rate), 0))[:n]
    yield "one-reader-echo", echo, [echo]
    turns = [np.pad(s, (i * n, (2 - i) * n)) for i, s in enumerate(refs)]
    yield "three-in-turns", sum(turns), turns
    other, sr = sf.read(sources / "1284-1180-0005.flac", dtype="float32")
    assert sr == rate
    for name, source in [
        ("fourth-reader", other),
        *[
            (
                label,
                load_audio(
                    songs / f"hdemucs_{stem}_segment.wav", target_rate=rate
                ).samples,
            )
            for label, stem in (("singer", "vocals"), ("instrument", "other"))
        ],
    ]:
        length = n - start
        # Use the loudest real excerpt of the required duration (not ASR or speaker labels).
        pos = max(
            range(0, len(source) - length + 1, rate // 50),
            key=lambda j: np.linalg.norm(source[j : j + length]),
        )
        z = source[pos : pos + length].copy()
        z[:64] *= np.linspace(0, 1, 64)
        z *= np.linalg.norm(a[start:]) / np.linalg.norm(z)
        extra = np.pad(z, (start, 0))
        spoken = [cut, b, c]
        yield (
            "instead-" + name,
            sum(spoken) + extra,
            [*spoken, extra] if name == "fourth-reader" else spoken,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sources", "songs", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    score_mixtures(
        cases(args.sources, args.songs, args.fetch), args.output, args.models_dir
    )
