"""Score fixed rows of the Libri2Mix and Libri3Mix clean/min test recipes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import soundfile as sf
from scored_dialogue import score_mixtures
from stereo_sources import fetch_files

REVISION = "b898ca375c03e4039cdb3dbe3dd485aad58ec7d1"
RECIPES = {
    2: "e3d4dc64a03fbbb00ba807a821df2994dbc0c3a9c6fe6a176cfa14949bd8624e",
    3: "83c7e053c6741b2d6268a4b03ca8344c5a23c51ea5560450baeed574fd59cbb8",
}


_BATCHES = {
    "first": (0, 5, "librimix_sources.json"),
    "next": (5, 15, "librimix_next_sources.json"),
    "holdout": (15, 25, "librimix_holdout_sources.json"),
    "26-35": (25, 35, "librimix_26_35_sources.json"),
    "36-45": (35, 45, "librimix_36_45_sources.json"),
    "46-55": (45, 55, "librimix_46_55_sources.json"),
    "61-70": (60, 70, "librimix_61_70_sources.json"),
    "56-60": (55, 60, "librimix_56_60_sources.json"),
}


def cases(root, fetch, *, batch="first"):
    start, stop, name = _BATCHES[batch]
    manifest = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
    sources = {k + ".flac": v for k, v in manifest.items()}
    if fetch:
        fetch_files(root, sources)
    for name, (_, checksum) in sources.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Invalid LibriSpeech sample: {name}")
    for count, digest in RECIPES.items():
        path = root / f"libri{count}mix_test-clean.csv"
        if fetch and not path.exists():
            url = f"https://raw.githubusercontent.com/JorisCos/LibriMix/{REVISION}/metadata/Libri{count}Mix/{path.name}"
            with urlopen(url, timeout=30) as f:
                payload = f.read()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Unexpected recipe: {path.name}")
            path.write_bytes(payload)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid manifest: {path}")
        with path.open(newline="") as f:
            for j, row in enumerate(islice(csv.DictReader(f), start, stop), start + 1):
                refs = []
                for i in range(1, count + 1):
                    src = Path(row[f"source_{i}_path"]).name
                    if src not in sources:
                        raise ValueError(f"Unpinned audio: {src}")
                    x, rate = sf.read(root / src, dtype="float32")
                    if rate != 16000 or x.ndim != 1:
                        raise ValueError(f"Expected mono 16 kHz: {src}")
                    refs.append(x * float(row[f"source_{i}_gain"]))
                n = min(map(len, refs))
                refs = [z[:n] for z in refs]
                yield f"{count}mix-{j:02}", sum(refs), refs
                if count == 2 and j in (start + 1, start + 2):
                    yield f"single-{j:02}", refs[0], refs[:1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models-dir", type=Path)
    p.add_argument(
        "--seconds", type=float, help="score a fixed prefix of each recipe in seconds"
    )
    batches = p.add_mutually_exclusive_group()
    batches.add_argument("--batch", choices=tuple(_BATCHES), help="fixed recipe range")
    batches.add_argument(
        "--next-ten",
        action="store_const",
        const="next",
        dest="batch",
        help="use test recipes 6–15 and two single controls",
    )
    batches.add_argument(
        "--holdout",
        action="store_const",
        const="holdout",
        dest="batch",
        help="use test recipes 16–25 and two single controls",
    )
    p.set_defaults(batch="first")
    args = p.parse_args()
    scenes = cases(args.sources, args.fetch, batch=args.batch)
    if args.seconds is not None:
        if not 0 < args.seconds < float("inf") or round(16000 * args.seconds) < 1:
            p.error("--seconds must cover at least one sample")
        stop = round(16000 * args.seconds)
        scenes = (
            (name, x[:stop], [v[:stop] for v in refs]) for name, x, refs in scenes
        )
    score_mixtures(
        scenes,
        args.output,
        args.models_dir,
    )
