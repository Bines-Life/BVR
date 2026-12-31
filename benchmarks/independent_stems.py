"""Compare the legacy and additive exports from the same revision, weights and blind inputs.

Usage: python benchmarks/independent_stems.py SOURCES MODELS NEW_OUTPUT
SOURCES: prepared AISHELL-1/MIR-1K files for mandarin_soundtracks.py --extra-pairs.
Report includes missing tracks, original-RMS reconstruction error, muting leakage and SI-SDR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from mandarin_soundtracks import RATE, fixtures
from scipy.signal import lfilter

from bvr import Decomposer, DecompositionConfig
from bvr.evaluation.separation import si_sdr

KINDS = ("speech", "music_vocals", "music", "background")


def rms(x):
    return np.sqrt(np.mean(x.astype(np.float64) ** 2))


def noise(n, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    z = lfilter([1], [1, -0.90], rng.standard_normal(n)) * (
        0.7 + 0.3 * np.sin(2 * np.pi * 0.61 * t)
    )
    return np.asarray(z / rms(z), dtype=np.float32)


def cases(src):
    selected = (f for f in fixtures(src, extra_pairs=True) if f[0].endswith("-both0"))
    for idx, (name, sources, start, ix) in enumerate(selected):
        bg = noise(sources.shape[1], 5100 + idx) * (
            rms(sources[0, start + ix]) * 10 ** (-12 / 20)
        )
        yield name, np.stack([*sources, bg]).astype(np.float32)
    src_audio, sr = sf.read(src / "abjones_1_01.wav", dtype="float32")
    assert sr == RATE
    m, v = src_audio.T
    z = np.zeros_like(v)
    b = noise(len(m), 9000) * rms(m) * 10 ** (-6 / 20)
    for name, ref in [
        ("music-only", [z, z, m, z]),
        ("music-and-noise", [z, z, m, b]),
        ("song-and-music", [z, v, m, z]),
        ("noise-only", [z, z, z, b]),
    ]:
        yield name, np.asarray(ref, np.float32)


def field_cases(src, esc):
    """Out-of-fixture controls. Download the three named WAVs from ESC-50/audio separately."""
    from hashlib import sha256

    from bvr.audio import load_audio

    recordings = (
        (
            "rain",
            "5-181766-A-10.wav",
            "608fcc0bef32512e2a984c7d3d2cac8ea161f6337ec0056850a6d34f07f8db35",
        ),
        (
            "footsteps",
            "5-234263-A-25.wav",
            "b83813a8a07ac187c280204b4ac4a015c0cff5a84bf5a7b7e3aa03b6e726910d",
        ),
        (
            "engine",
            "5-209992-A-44.wav",
            "502bb337b61dfa4080eb22b9098a2b38f975c1544933187f530a5552eb7bd32d",
        ),
    )
    music = sf.read(src / "bobon_1_01.wav", dtype="float32")[0][: 5 * RATE, 0]
    zero = np.zeros_like(music)
    for label, file, digest in recordings:
        path = esc / file
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected recording: {file}")
        bg = load_audio(path).samples[: len(music)]
        bg = bg * (rms(music) / rms(bg) * 10 ** (-6 / 20))
        yield label, np.asarray([zero, zero, music, bg], np.float32)


def grade(folder, project, refs):
    src = sf.read(folder / "master.wav", dtype="float64")[0]
    outputs = np.zeros((4, len(src)), np.float64)
    counts = np.zeros(4, int)
    for tr in project.tracks:
        if tr.kind.value in KINDS:
            j = KINDS.index(tr.kind.value)
            outputs[j] += sf.read(folder / tr.file, dtype="float64")[0]
            counts[j] += 1
    active = np.flatnonzero(np.any(refs, axis=1))
    # Signed amplitude gains against all concurrent references (not energy fractions).
    A = refs[active].T.astype(np.float64)
    fit = np.linalg.lstsq(A - A.mean(0), outputs.T - outputs.T.mean(0), rcond=None)[0]

    def error(y):
        return float(rms(y - src) / rms(src))

    return {
        "present": dict(zip(KINDS, counts.tolist(), strict=True)),
        "reference_si_sdr_db": {
            KINDS[i]: si_sdr(outputs[i], refs[i]) if counts[i] else None for i in active
        },
        "four_bus_error_ratio": error(outputs.sum(0)),
        "legacy_bus_error_ratio": error(outputs[[0, 1, 3]].sum(0)),
        "gain_matrix": {
            KINDS[i]: dict(zip(KINDS, g.tolist(), strict=True))
            for i, g in zip(active, fit, strict=True)
        },
        "warnings": project.warnings,
        "seconds": project.processing_seconds,
    }


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("sources", "models", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--field-recordings",
        type=Path,
        help="run the three real-environment controls instead of the synthetic set; pass local ESC-50/audio",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows = {}
    # One model configuration in memory at a time. Only mixture goes into the decomposer.
    for mode in ("all", "remix"):
        engine = Decomposer(
            DecompositionConfig(single=mode, auto_download=False, num_threads=2),
            models_dir=args.models,
        )
        inputs = (
            field_cases(args.sources, args.field_recordings)
            if args.field_recordings
            else cases(args.sources)
        )
        for name, refs in inputs:
            x = refs.sum(0)
            gain = min(1.0, 0.80 / max(1e-12, float(np.abs(x).max())))
            refs = refs * gain
            folder = args.output / mode / name
            project = engine.decompose((refs.sum(0), RATE), folder)
            row = grade(folder, project, refs)
            rows.setdefault(name, {})[mode] = row
            print(
                mode,
                name,
                row["reference_si_sdr_db"],
                row["four_bus_error_ratio"],
                flush=True,
            )
            (args.output / "scores.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False)
            )
        del engine


if __name__ == "__main__":
    main()
