"""Score unknown-count speech in shared/different echoes and a recorded VOiCES room."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from activity_scenes import activity_cases
from echo_scenes import cases, challenge_cases, unseen_cases
from stereo_dialogue import RATE, run
from stereo_sources import verify

from bvr import Decomposer, DecompositionConfig
from bvr.audio import load_audio

RIR_URL = "https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav"
RIR_SHA = "fb3b9f78a7861badba4c4a74dc75398bfc8d4cc0c30cacf4381715a28b0bbcf2"


def room_kernel(path, fetch):
    if not path.is_file() and fetch:
        with urlopen(RIR_URL, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != RIR_SHA:
            raise ValueError("unexpected room fixture checksum")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != RIR_SHA:
        raise ValueError(
            "use --fetch-room to fetch the pinned torchaudio VOiCES fixture"
        )
    rir = load_audio(path).samples[round(1.01 * RATE) : round(1.30 * RATE)]
    return rir / np.linalg.norm(rir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("room", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--fetch-room", action="store_true")
    p.add_argument("--cases", nargs="+")
    p.add_argument(
        "--challenge",
        action="store_true",
        help="test quiet voices, a changing path and a recorded room plus delay",
    )
    p.add_argument(
        "--unseen",
        action="store_true",
        help="use three reserved speakers on five frozen scenes",
    )
    p.add_argument(
        "--activity-holdout",
        action="store_true",
        help="score short overlap, same-reader double takes and room controls",
    )
    args = p.parse_args()
    if sum((args.challenge, args.unseen, args.activity_holdout)) > 1:
        p.error("choose one scene set")
    verify(
        args.sources,
        mono_holdout=not (args.unseen or args.activity_holdout),
        echo_holdout=args.unseen,
        activity_holdout=args.activity_holdout,
    )
    rir = room_kernel(args.room, args.fetch_room)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("use an empty output directory")
    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=args.models_dir,
    )
    report = {}
    for name, mix, refs in (
        activity_cases
        if args.activity_holdout
        else unseen_cases
        if args.unseen
        else challenge_cases
        if args.challenge
        else cases
    )(args.sources, rir):
        if args.cases and name not in args.cases:
            continue
        f = out / name
        f.mkdir()
        scale = min(1.0, 0.85 / np.abs(mix).max())
        mix = (scale * mix).astype("float32")
        refs = [x * scale for x in refs]
        for label, x in [
            ("mix", mix),
            *[(f"speech_{i + 1}", r) for i, r in enumerate(refs)],
        ]:
            sf.write(f / (label + ".wav"), x, RATE, subtype="FLOAT")
        report[name] = {"expected": len(refs), **run(e, mix, f / "project", refs)}
        print(name, report[name], flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
