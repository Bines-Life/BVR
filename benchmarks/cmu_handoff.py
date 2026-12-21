"""Rebuild nine aligned CMU ARCTIC reference mixtures for bvr evaluate stems."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import soundfile as sf

_REVISION = "b88ad416e092c4dfdffc6071f4b8e2d057a160f9"
_RATE = 16000


def recording(row: dict[str, str], cache: Path) -> np.ndarray:
    name = row["file"]
    path = cache / f"{name}.wav"
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
    ):
        query = urlencode(
            {
                "dataset": "MikhailT/cmu-arctic",
                "config": "default",
                "split": name.split("-")[0],
                "offset": row["row"],
                "length": 1,
            }
        )
        with urlopen(
            "https://datasets-server.huggingface.co/rows?" + query, timeout=30
        ) as response:
            sample = json.load(response)["rows"][0]["row"]
        url = sample["audio"][0]["src"]
        if _REVISION not in url or Path(sample["file"]).stem != name:
            raise ValueError(f"Unexpected dataset revision or clip for {name}")
        with urlopen(url, timeout=30) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Recording checksum mismatch for {name}")
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(raw)
        Path(temp.name).replace(path)
    samples, rate = sf.read(path, dtype="float32")
    if rate != _RATE or samples.ndim != 1 or not np.any(samples):
        raise ValueError(f"Expected a non-silent mono 16 kHz recording for {name}")
    return samples / np.sqrt(np.mean(samples**2))


def write_case(
    destination: Path,
    clips: dict[str, np.ndarray],
    entries: list[tuple[str, int, float]],
) -> None:
    roles = list(dict.fromkeys(part[0] for part, _, _ in entries))
    end = max(start + len(clips[part]) for part, start, _ in entries)
    references = np.zeros((len(roles), end), dtype=np.float32)
    for part, start, rms in entries:
        wave = clips[part] * rms
        references[roles.index(part[0]), start : start + len(wave)] += wave
    references *= min(1.0, 0.95 / np.max(np.abs(references.sum(axis=0))))
    destination.mkdir(parents=True, exist_ok=True)
    sf.write(destination / "mix.wav", references.sum(axis=0), _RATE, subtype="FLOAT")
    for index, ref in enumerate(references):
        sf.write(destination / f"ref{index}.wav", ref, _RATE, subtype="FLOAT")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    cache = output / "sources"
    cache.mkdir(exist_ok=True, parents=True)
    cohorts: dict[str, dict[str, np.ndarray]] = {}
    with (
        Path(__file__)
        .with_name("cmu_handoff_sources.csv")
        .open(encoding="utf-8", newline="") as manifest
    ):
        for row in csv.DictReader(manifest):
            cohorts.setdefault(row["cohort"], {})[row["part"]] = recording(row, cache)
    for cohort, clips in cohorts.items():
        prefix = "" if cohort == "original" else f"{cohort}-"
        first = ("a0", 0, 0.055)
        companion = ("c2", 3200, 0.050)
        change = len(clips["a0"])
        for scene, entries in (
            ("duet", [first, ("b0", 1920, 0.050)]),
            ("handoff", [first, ("b1", change, 0.055), companion]),
            ("repeat", [first, ("a1", change, 0.055), companion]),
        ):
            write_case(output / (prefix + scene), clips, entries)


if __name__ == "__main__":
    main()
