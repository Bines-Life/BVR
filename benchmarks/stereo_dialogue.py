"""Compare the unknown-count decomposer on a stereo mix and its exact downmix.

Use the public source clips listed in docs/STEREO_EVALUATION.md. Never feed
reference stems or pan coefficients to the decomposer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from stereo_sources import verify

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

RATE = 16000
L1, L2, L3 = "198-209-0000.ogg", "3436-172162-0000.ogg", "5703-47212-0000.ogg"
E1, E2, E3 = "6930-75918-0000.flac", "4446-2275-0005.flac", "8555-284447-0001.flac"
H1, H2, H3 = "2094-142345-0042.flac", "1089-134686-0017.flac", "237-134493-0012.flac"
Z1, Z2, Z3 = "fangjun-sr-1.wav", "leijun-sr-1.wav", "liudehua-sr-1.wav"
MUSIC = "147793__setuniman__sweet-waltz-0i-22mi.ogg"
# Name, two source files, source offsets, delay of B, left/right positions.
CASES = [
    ("full", L2, L3, 0, 1, 0, 0.55, -0.55),
    ("partial", L1, L2, 0, 0, 3, 0.65, -0.65),
    ("opposite", L3, L1, 1, 0, 2, -0.40, 0.75),
    ("en-short", E1, E2, 0, 0, 0.45, -0.80, 0.30),
    ("en-unequal", E3, E1, 0, 0, 0, 0.65, -0.55),
    ("zh", Z1, Z2, 0, 0, 0, -0.70, 0.45),
    ("zh-offset", Z2, Z3, 0, 0, 0.65, 0.70, -0.45),
    ("unseen-a", H1, H2, 0, 0, 0.35, -0.6, 0.45),
    ("unseen-b", H3, H1, 0, 0, 0, 0.70, -0.8),
    ("dual-mono", L2, L3, 0, 1, 0, 0, 0),
]


def voice(root: Path, name: str, offset: float, level: float):
    samples = (
        load_audio(root / name, target_rate=RATE)
        .samples[round(offset * RATE) : round((offset + 10) * RATE)]
        .copy()
    )
    return samples * (level / np.sqrt(np.mean(samples * samples)))


def pan(a, b, pa, pb):
    return np.column_stack(((1 + pa) * a + (1 + pb) * b, (1 - pa) * a + (1 - pb) * b))


def cases(root: Path):
    for name, one, two, lo, hi, delay, pa, pb in CASES:
        a, b = voice(root, one, lo, 0.065), voice(root, two, hi, 0.05)
        start = round(RATE * delay)
        n = max(len(a), len(b) + start)
        a = np.pad(a, (0, n - len(a)))
        b = np.pad(b, (start, n - len(b) - start))
        yield name, pan(a, b, pa, pb), [a, b]
    a = voice(root, L1, 0, 0.065)
    n = len(a)
    t = np.arange(n) / RATE
    zero = np.zeros_like(a)
    yield "single-center", pan(a, zero, 0, 0), [a]
    yield "single-moving", pan(a, zero, np.where(t % 2 < 1, 0.8, -0.6), 0), [a]
    echo = np.pad(0.40 * a, (round(0.18 * RATE), 0))[:n]
    yield "single-echo", pan(a, echo, 0.7, -0.65), [a + echo]
    # Two distinct passages spoken by the same individual, with no repeated waveform.
    n = 5 * RATE
    a = a[:n]
    other = voice(root, L1, 6, 0.05)[:n]
    yield "same-person-overdub", pan(a, other, 0.8, -0.5), [a + other]
    music = voice(root, MUSIC, 5, 0.032)[:n]
    yield "one-voice-and-music", pan(a, music, 0.6, -0.6), [a]
    b = voice(root, L2, 0, 0.05)[:n]
    stereo = pan(a, b, 0.7, -0.5)
    yield "two-voices-centered-music", stereo + music[:, None], [a, b]


def run(engine, mix, folder, refs):
    proj = engine.decompose((mix, RATE), folder)
    speech = [t for t in proj.tracks if t.kind is TrackKind.SPEECH]
    est = [load_audio(folder / t.file).samples for t in speech]
    mid = (
        mix if mix.ndim == 1 else mix.mean(axis=1, dtype=np.float64).astype(np.float32)
    )
    # A cappella controls have human vocals but no spoken reference. Record
    # false speaker tracks directly rather than inventing a silent speaker.
    if not refs:
        return {
            "count": len(speech),
            "route": proj.metadata["separation_route"],
            "si_sdr": [],
            "mean_with_missing": None,
            "warnings": list(proj.warnings),
        }
    score, _, _, _, _, order = permutation_metrics(
        mid, est, refs, compute_audio_metrics=False
    )
    # Report missing speakers explicitly instead of treating a placeholder score
    # as the SDR of a speaker that has an output.
    per_voice = [
        round(si_sdr(est[i], ref), 3) if i < len(est) else None
        for i, ref in zip(order, refs, strict=True)
    ]
    return {
        "count": len(est),
        "route": proj.metadata["separation_route"],
        "si_sdr": per_voice,
        "mean_with_missing": round(score, 3),
        "warnings": list(proj.warnings),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    args = p.parse_args()
    verify(args.sources)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        p.error("use an empty output directory")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=args.models_dir,
    )
    report = []
    for name, stereo, refs in cases(args.sources):
        folder = args.output / name
        folder.mkdir()
        scale = min(1, 0.85 / np.max(np.abs(stereo)))
        stereo = (scale * stereo).astype(np.float32)
        refs = [r * scale for r in refs]
        sf.write(folder / "mix.wav", stereo, RATE, subtype="FLOAT")
        for i, ref in enumerate(refs):
            sf.write(folder / f"reference_{i + 1}.wav", ref, RATE, subtype="FLOAT")
        baseline = run(
            engine,
            stereo.mean(axis=1, dtype=np.float64).astype(np.float32),
            folder / "downmix",
            refs,
        )
        observed = run(engine, stereo, folder / "stereo", refs)
        row = {
            "case": name,
            "expected": len(refs),
            "downmix": baseline,
            "stereo": observed,
        }
        report.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
