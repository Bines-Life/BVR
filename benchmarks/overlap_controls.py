"""Change who is audible without supplying the answer to BVR."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from librimix_prefix import cases as recipes
from scored_dialogue import score_mixtures
from song_sources import prepare
from stereo_dialogue import RATE

from bvr.audio import load_audio


def cases(sources, songs, fetch):
    _, _, refs = next(
        row for row in recipes(sources, fetch, batch="next") if row[0] == "3mix-09"
    )
    prepare(songs, download=fetch)
    a, b, c = refs
    n = len(b)
    singer = load_audio(songs / "hdemucs_vocals_segment.wav", target_rate=RATE).samples[
        :n
    ]
    if np.linalg.norm(singer) < 1e-8:
        raise ValueError("Missing isolated singer")
    singer = np.pad(singer, (0, n - len(singer)))
    singer = singer * (np.linalg.norm(b) / np.linalg.norm(singer))
    yield "without-second", a + c, [a, c]
    yield "second-alone", b, [b]
    echoed = b + np.pad(0.30 * b, (round(0.18 * RATE), 0))[:n]
    yield "second-with-echo", echoed, [echoed]
    yield "quieter-second", a + 0.65 * b + c, [a, 0.65 * b, c]
    yield "singer-instead-of-second", a + singer + c, [a, c]
    turns = [np.pad(z, (i * n, (2 - i) * n)) for i, z in enumerate(refs)]
    yield "same-three-in-turns", sum(turns), turns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "songs", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--models-dir", type=Path)
    args = parser.parse_args()
    score_mixtures(
        cases(args.sources, args.songs, args.fetch), args.output, args.models_dir
    )
