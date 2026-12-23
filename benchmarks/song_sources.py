"""Fetch music evaluation examples containing original recorded vocal stems."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

FALCON = "Falcon.stem.mp4"
BASE = "https://download.pytorch.org/torchaudio/tutorial-assets/"
SOURCE = {
    FALCON: (
        "https://raw.githubusercontent.com/faroit/stempeg/master/stempeg/data/The%20Easton%20Ellises%20-%20Falcon%2069.stem.mp4",
        "874a2552f4d6e2421789e9816f0db58337e97e20539579e34a6100029e3cde5d",
    )
}
for stem, sha in {
    "vocals": "11bd5e7ae81a3984c8e7e9e56cb3ea9116bb874d9893b040d71657e47ff7d8b8",
    "drums": "c600f7732fb7cb2b08d582156f99886a21ba068c6b397a412c1a9f26613f3de9",
    "bass": "d262ddfd87869f464a1d417f9db66ff409ac60ff71078c885df35f9af4ee7c83",
    "other": "739b76a7c1e0cee3dd34a627ba3cdd98392070088ea7c1c0fb82d407795d0d85",
}.items():
    name = f"hdemucs_{stem}_segment.wav"
    SOURCE[name] = (BASE + name, sha)


def prepare(folder, *, download=False):
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in SOURCE.items():
        p = folder / name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            continue
        if not download:
            raise ValueError(f"run benchmarks/song_sources.py to fetch {name}")
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"unexpected content for {name}")
        p.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory, download=True)
