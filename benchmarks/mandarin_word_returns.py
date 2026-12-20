"""Matched Mandarin word returns, absent words, and new speakers after a different reader."""

from pathlib import Path

import numpy as np
from mandarin_fragments import check_sources
from mandarin_interjections import word_cases
from mandarin_soundtracks import PAIRS, RATE, _utterance

# Freeze word boundaries on the isolated recording before looking at a BVR output.
NEW_WORDS = (
    (
        "accelerate",
        "加快",
        "BAC009S0905W0206",
        "BAC009S0905W0207",
        0.37,
        0.97,
        "Kenshin_1_01",
        "441f2c464eff4aacdf879ce37e44fd4f88e36faa409a7ee8dc09546a76b9b08c",
    ),
    (
        "join",
        "联手",
        "BAC009S0766W0365",
        "BAC009S0766W0403",
        1.04,
        1.46,
        "annar_1_01",
        "58a6e837f69d494905505e0769f8fef40c46b4235a46e47d7ba490b87b1c4935",
    ),
)
NEW_SOURCES = (
    (
        4300,
        "BAC009S0905W0206",
        "fd7e2270715a7a083ff967078c8bc68e4b28f995dfe6c7e13d41441d086bb36a",
    ),
    (
        4301,
        "BAC009S0905W0207",
        "6f73bc668736480e06f1473a386f18273391a25deda39a85e8fc90b3e69af0b5",
    ),
    (
        5500,
        "BAC009S0766W0365",
        "9199582f90fde81818931f51f2a8926896d7c98cfd2d3472f6714c3ec2a5dd7b",
    ),
    (
        5501,
        "BAC009S0766W0403",
        "922d3876c4180a0bf1a05fd172e3542e3752071d9ac906132198e37061ae4c1e",
    ),
)


def held_out(root: Path, fetch=False):
    return word_cases(root, fetch, words=NEW_WORDS, sources=NEW_SOURCES)


def with_different_reader(cases, readers_dir: Path):
    check_sources(readers_dir, False)
    return _replace_reader(
        cases, readers_dir, [(case, reader) for case, _, reader, _, _ in PAIRS]
    )


def with_held_out_reader(cases, readers_dir: Path, fetch=False):
    from mandarin_sung_roles import READERS

    enrolled = READERS[1::2]
    check_sources(readers_dir, fetch, enrolled)
    return _replace_reader(
        cases, readers_dir, [(reader, reader) for _, reader, _ in enrolled]
    )


def _replace_reader(cases, readers_dir, readers):
    for name, refs, start, indices in cases:
        if name.endswith("-control"):
            continue
        length = np.flatnonzero(refs[0, :start])[-1] + 1
        for case, reader in readers:
            q = np.zeros(length, np.float32)
            other = _utterance(readers_dir / (reader + ".wav"))
            q[: min(length, len(other))] = other[:length]
            q *= np.linalg.norm(refs[0, :length]) / np.linalg.norm(q)
            variant = refs.copy()
            variant[0, :length] = q
            # Only the earlier voice changes; every sample of the scored word,
            # singer, and accompaniment is identical to the positive example.
            yield name + "-stranger-" + case, variant, start, indices


def per_speaker(project, refs, start, indices):
    """Report the gains of the independent earlier voice and scored word on *each* stem."""
    import json

    import soundfile as sf

    timeline = json.loads((project / "timeline.json").read_text())
    cue = refs[0, :start]
    rows = []
    for tr in timeline["tracks"]:
        if tr["kind"] != "speech":
            continue
        y, rate = sf.read(project / tr["file"], dtype="float32")
        if rate != RATE:
            raise ValueError("export and reference sample rates differ")
        gains = np.linalg.lstsq(
            refs[:, start + indices].T, y[start + indices], rcond=None
        )[0]
        rows.append(
            {
                "track": tr["track_id"],
                "file": tr["file"],
                "cue_gain": float(cue @ y[:start] / (cue @ cue)),
                "word_gain": float(gains[0]),
                "singer_gain": float(gains[1]),
            }
        )
    return rows


def main():
    import argparse
    import json
    from itertools import chain

    from mandarin_soundtracks import score

    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("word_sources", type=Path)
    p.add_argument(
        "other_readers",
        type=Path,
        help="AISHELL directory containing the four different preceding readers",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument(
        "--holdout-readers", type=Path, help="另取两位普通话读者替换四个词的前文"
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory")
    check_sources(args.other_readers, args.fetch)
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=args.threads),
        models_dir=args.models_dir,
    )
    cases = list(word_cases(args.word_sources, args.fetch))
    extra = list(held_out(args.word_sources, args.fetch))
    rows = {}
    for name, refs, start, ix in chain(
        cases,
        extra,
        with_different_reader(cases, args.other_readers),
        with_held_out_reader([*cases, *extra], args.holdout_readers, args.fetch)
        if args.holdout_readers
        else (),
    ):
        dest = args.output / name
        engine.decompose((refs.sum(0), RATE), dest)
        rows[name] = {
            "buses": score(dest, refs, start, ix),
            "speakers": per_speaker(dest, refs, start, ix),
        }
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
