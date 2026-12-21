"""Compare overlapping dialogue and accompaniment to the known source waveforms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from stereo_dialogue import (
    E2,
    E3,
    H1,
    H2,
    H3,
    L1,
    L2,
    L3,
    MUSIC,
    RATE,
    Z1,
    Z2,
    pan,
    voice,
)
from stereo_sources import RAGTIME, SONG, verify

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


def cases(src):
    # Music level, stereo balance, voice delay, and recording duration vary.
    for name, x, y, music, delay, duration, bed_level, positions in [
        ("center-waltz", L1, L2, MUSIC, 0, 5, 0.032, (0.7, -0.5, 0)),
        ("offset-ragtime", E3, E2, RAGTIME, 0.7, 8, 0.045, (-0.65, 0.65, 0.16)),
        ("chinese-waltz", Z1, Z2, MUSIC, 0.3, 5, 0.028, (0.6, -0.5, -0.05)),
        ("strong-ragtime", H2, H3, RAGTIME, 0.35, 6, 0.07, (-0.75, 0.55, 0.1)),
        ("holdout-ragtime", H1, L3, RAGTIME, 0.45, 7, 0.038, (-0.4, 0.78, 0.12)),
        ("same-position", L1, L2, MUSIC, 0, 5, 0.032, (0.1, 0.1, 0.1)),
    ]:
        a = voice(src, x, 0, 0.065)[: round(duration * RATE)]
        b = voice(src, y, 0, 0.05)[: round((duration - delay) * RATE)]
        start = round(delay * RATE)
        n = max(len(a), len(b) + start)
        a = np.pad(a, (0, n - len(a)))
        b = np.pad(b, (start, n - start - len(b)))
        bed = voice(src, music, 5, bed_level)[:n]
        pa, pb, pm = positions
        stereo = pan(a, b, pa, pb) + pan(bed, np.zeros_like(bed), pm, 0)
        yield name, stereo, [a, b], bed
        if name == "center-waltz":
            yield (
                "mono-waltz",
                stereo.mean(axis=1, dtype=np.float64).astype(np.float32),
                [a, b],
                bed,
            )
    n = 5 * RATE
    a = voice(src, L1, 0, 0.065)[:n]
    b = voice(src, L2, 0, 0.05)[:n]
    m = voice(src, MUSIC, 5, 0.032)[:n]
    yield "one-with-music", pan(a, m, 0.6, -0.6), [a], m
    other = voice(src, L1, 6, 0.05)[:n]
    yield "overdub-one-identity", pan(a, other, 0.7, -0.5) + m[:, None], [a + other], m
    song = voice(src, SONG, 42, 0.06)[:n]
    yield "one-with-vocal-song", pan(a, song, 0.65, -0.25), [a], song
    # Repeat passages with changing levels and a continuous music bed. Score
    # each half in the same output order to expose a local speaker swap.
    left = np.concatenate((a, 0.85 * a, a))
    right = np.concatenate((b, b, 0.80 * b))
    long_bed = np.concatenate([voice(src, MUSIC, t, 0.032)[:n] for t in (5, 10, 15)])
    yield (
        "long-overlap",
        pan(left, right, 0.7, -0.5) + long_bed[:, None],
        [left, right],
        long_bed,
    )
    a = a.copy()
    b = b.copy()
    a[round(2.35 * RATE) :] = 0
    b[: round(2.65 * RATE)] = 0
    yield "alternating", pan(a, b, 0.7, -0.5) + m[:, None], [a, b], m


def score(folder, project, refs, bed):
    def audio(kind):
        return [
            load_audio(folder / t.file).samples
            for t in project.tracks
            if t.kind is kind
        ]

    speech = audio(TrackKind.SPEECH)
    bg = audio(TrackKind.BACKGROUND)
    music = audio(TrackKind.MUSIC)
    mix = sum(refs) + bed
    _, _, _, _, _, order = permutation_metrics(
        mix, speech, refs, compute_audio_metrics=False
    )

    def unwanted(signal, keep):
        # Fit all clean references jointly so the target's natural correlation
        # with the other utterance does not masquerade as leakage.
        basis = np.column_stack([*refs, bed]).astype(float)
        c = np.linalg.lstsq(basis, signal, rcond=None)[0]
        e = c * c * (basis * basis).sum(axis=0)
        return [
            round(float(10 * np.log10(max(1e-12, v) / max(e[keep], 1e-12))), 2)
            for v in e
        ]

    arr = speech + bg + audio(TrackKind.MUSIC_VOCALS)
    err = np.linalg.norm(mix - sum(arr)) / np.linalg.norm(mix)
    return {
        "speakers": len(speech),
        "oracle_speakers": len(refs),
        "verified_seconds": round(
            sum(
                b - a
                for a, b in project.metadata.get(
                    "music_first_verified_overlap_intervals", []
                )
            ),
            3,
        ),
        "si_sdr_per_half": [
            [
                round(si_sdr(chunk, target), 3)
                for chunk, target in zip(
                    np.array_split(speech[i], 2), np.array_split(ref, 2), strict=True
                )
            ]
            if i < len(speech)
            else None
            for i, ref in zip(order, refs, strict=True)
        ]
        if len(mix) >= 10 * RATE
        else None,
        "route": project.metadata["separation_route"],
        "speech_si_sdr": [
            round(si_sdr(speech[i], r), 3) if i < len(speech) else None
            for i, r in zip(order, refs, strict=True)
        ],
        "projections_db": [
            unwanted(speech[i], j) if i < len(speech) else None
            for j, i in enumerate(order)
        ],
        "music_si_sdr": round(si_sdr(music[0], bed), 3) if music else None,
        "background_si_sdr": round(si_sdr(bg[0], bed), 3) if bg else None,
        "background_projections_db": unwanted(bg[0], len(refs)) if bg else None,
        "relative_sum_error": round(float(err), 6),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--cases", nargs="+", help="run only these named cases")
    args = p.parse_args()
    verify(args.sources, music=True)
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        p.error("use an empty output directory")
    e = Decomposer(
        DecompositionConfig(num_threads=4, auto_download=False),
        models_dir=args.models_dir,
    )
    results = {}
    for name, mix, refs, bed in cases(args.sources):
        if args.cases and name not in args.cases:
            continue
        out = args.output / name
        out.mkdir()
        scale = min(1, 0.85 / np.max(abs(mix)))
        mix = (mix * scale).astype("float32")
        refs = [a * scale for a in refs]
        bed = bed * scale
        for filename, snd in [
            ("mix", mix),
            ("bed", bed),
            *[(f"reference_{i + 1}", a) for i, a in enumerate(refs)],
        ]:
            sf.write(out / (filename + ".wav"), snd, RATE, subtype="FLOAT")
        project = e.decompose(out / "mix.wav", out / "project")
        results[name] = score(out / "project", project, refs, bed)
        print(name, results[name], flush=True)
        (args.output / "report.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
