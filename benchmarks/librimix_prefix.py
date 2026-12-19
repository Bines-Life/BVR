"""Score the first five LibriMix clean/min test recipes for both two and three people."""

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


def cases(root, fetch):
    manifest = json.loads(Path(__file__).with_name("librimix_sources.json").read_text())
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
            for j, row in enumerate(islice(csv.DictReader(f), 5), 1):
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
                if count == 2 and j in (1, 2):
                    yield f"single-{j:02}", refs[0], refs[:1]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--models-dir", type=Path)
    args = p.parse_args()
    score_mixtures(cases(args.sources, args.fetch), args.output, args.models_dir)
