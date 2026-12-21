"""Centered Mandarin dialogue and Chinese karaoke; keep clean sources out of BVR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from mandarin_extra_pairs import EXTRA_PAIRS, EXTRA_SOURCES
from mandarin_fragments import check_sources

RATE = 16000
MIR = "https://huggingface.co/datasets/AnhP/Mir-1k-use-DJCM-training/resolve/d6b7565ab4d85c0fa752eeb3ac63618c94620edd/MIR-1K/Wavfile/"
# Different readers AND singers in development and the held-out pairs.
PAIRS = (
    (
        "dev-a",
        "BAC009S0770W0199",
        "BAC009S0770W0210",
        "abjones_1_01",
        "1f1ff5f4690ff83b9370f20fef4b91172913ec68089511d7ff3a5a5aea7c92c2",
    ),
    (
        "dev-b",
        "BAC009S0913W0394",
        "BAC009S0913W0343",
        "Ani_1_01",
        "c765fad88ac03eeec43c90977204bbb92dd45a37197a41b49964d31433346ddd",
    ),
    (
        "hold-c",
        "BAC009S0906W0378",
        "BAC009S0906W0146",
        "bobon_1_01",
        "ad80ea770238b4e01e17828350cc6230bddcb807aa584038ac773d2591a220eb",
    ),
    (
        "hold-d",
        "BAC009S0907W0446",
        "BAC009S0907W0444",
        "stool_2_05",
        "8c6b46402249b7e45316299bdb5f4670066ecce7ecf63c625f82ad1be17b3b40",
    ),
)


def active(x):
    h = RATE // 100
    z = x[: len(x) // h * h].reshape(-1, h)
    en = np.sqrt(np.mean(z * z, axis=1))
    return np.repeat(en > max(0.0005, 0.08 * en.max()), h)


def _read(path):
    x, r = sf.read(path, dtype="float32")
    if r != RATE:
        raise ValueError(f"expected 16 kHz: {path}")
    return x


def _utterance(path):
    x = _read(path)
    ix = np.flatnonzero(active(x))
    return x[max(0, ix[0] - 480) : ix[-1] + 481]


def fixtures(root: Path, *, fetch=False, extra_pairs=False, song_controls=False):
    check_sources(root / "aishell", fetch)
    if extra_pairs:
        check_sources(root / "aishell", fetch, EXTRA_SOURCES)
    rms = lambda x: np.sqrt(np.mean(x * x))
    for case, utterance, preceding, singer, digest in PAIRS + (
        EXTRA_PAIRS if extra_pairs else ()
    ):
        path = root / (singer + ".wav")
        if not path.exists() and fetch:
            with urlopen(MIR + path.name, timeout=30) as res:
                data = res.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"changed recording: {singer}")
            path.write_bytes(data)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"missing or wrong recording: {path}")
        source = _read(path)
        q = _utterance(root / "aishell" / (preceding + ".wav"))
        s = _utterance(root / "aishell" / (utterance + ".wav"))
        # Original MIR-1K stereo files are split-source: backing LEFT, singer RIGHT.
        b, v = source.T
        n = min(len(s), len(v), 4 * RATE)
        s, v, b = s[:n], v[:n], b[:n]
        ix = np.flatnonzero(active(s) & active(v))
        if len(ix) < RATE * 0.5:
            raise ValueError("insufficient simultaneous source activity")
        variants = (
            [("both", i) for i in (-3, 0, 3)]
            + [("speech", 0), ("song", 0), ("short", 0)]
            if case.startswith("dev")
            else [("both", 0), ("short", 0)]
        )
        for role, db in variants:
            target = 0.055
            v0 = v * (target / rms(v[ix]))
            s0 = s * (target / rms(s[ix]) * 10 ** (db / 20))
            b0 = b * (target * 0.72 / rms(b[ix]))
            anchor = q[: 5 * RATE] * target / rms(q[: 5 * RATE])
            if role == "short":
                cut = np.zeros(n)
                k = ix[len(ix) // 2]
                cut[max(k - 2400, 0) : min(k + 2400, n)] = 1
                s0 = s0 * cut
            if role == "song":
                s0 *= 0
                anchor *= 0
            if role == "speech":
                v0 *= 0
            pre = len(anchor) + RATE // 2
            start = pre + round(2.6 * RATE)
            duration = (n + start + RATE - 1) // RATE + 1
            refs = np.zeros((3, duration * RATE), np.float32)
            refs[0, : len(anchor)] = anchor
            refs[:, start : start + n] = np.stack([s0, v0, b0])
            if role != "speech":
                refs[1, pre:start] = source[-(start - pre) :, 1] * (target / rms(v[ix]))
                refs[2, pre:start] = source[-(start - pre) :, 0] * (
                    target * 0.72 / rms(b[ix])
                )
            yield f"{case}-{role}{db}", refs, start, ix
            if song_controls and role == "both" and db == 0:
                # The preceding reader provides a valid prompt but never speaks over the song.
                control = refs.copy()
                control[0, start:] = 0
                yield f"{case}-song-after-dialogue", control, start, ix


def score(project: Path, refs: np.ndarray, start: int, indices: np.ndarray):
    tl = json.loads((project / "timeline.json").read_text())
    ix = start + indices
    ref = refs[:, ix].T
    buses = {k: np.zeros(len(ix)) for k in ("speech", "music_vocals", "background")}
    for t in tl["tracks"]:
        if t["kind"] in buses:
            buses[t["kind"]] += _read(project / t["file"])[ix]
    rendered = np.stack(list(buses.values()), axis=1)
    gains = np.linalg.lstsq(ref, rendered, rcond=None)[0]

    def snr(i):
        z = ref[:, i]
        delta = z - rendered[:, i]
        return (
            round(
                float(10 * np.log10(max(1e-12, z @ z) / max(1e-12, delta @ delta))), 2
            )
            if np.any(z)
            else None
        )

    return {
        "speech_tracks": sum(t["kind"] == "speech" for t in tl["tracks"]),
        "spoken_to_speech": float(gains[0, 0]),
        "sung_to_speech": float(gains[1, 0]),
        "spoken_to_song": float(gains[0, 1]),
        "sung_to_song": float(gains[1, 1]),
        "spoken_snr_db": snr(0),
        "sung_snr_db": snr(1),
    }


def main():
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--song-controls",
        action="store_true",
        help="keep the preceding reader but omit all dialogue over the song",
    )
    p.add_argument(
        "--extra-pairs",
        action="store_true",
        help="also score two additional disjoint readers and singers",
    )
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        p.error("use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=3),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, refs, start, ix in fixtures(
        args.sources,
        fetch=args.fetch,
        extra_pairs=args.extra_pairs,
        song_controls=args.song_controls,
    ):
        dest = args.output / name
        e.decompose((refs.sum(0), RATE), dest)
        rows[name] = score(dest, refs, start, ix)
    (args.output / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
