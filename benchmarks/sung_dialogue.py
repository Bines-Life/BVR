"""Separate unknown-count dialogue over recorded songs; score singing separately."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from song_sources import FALCON, prepare
from stereo_dialogue import L1, L2, RATE, Z1, pan, voice
from stereo_sources import SONG, verify

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


def recorded_stems(path):
    # Container metadata lists four stems in order: Drums, Bass, Other, Vox.
    # The separate mastered mix (stream zero) is not part of the reference sum.
    stems = []
    for i in range(1, 5):
        with av.open(str(path)) as container:
            stream = container.streams.audio[i]
            data = np.concatenate(
                [f.to_ndarray().T for f in container.decode(stream)], axis=0
            )
            stems.append(
                load_audio(
                    (data, stream.codec_context.sample_rate), target_rate=RATE
                ).samples
            )
    return stems[-1], sum(stems[:3])


def scenes(src, stems):
    n = 5 * RATE
    a = voice(src, L1, 0, 0.065)[:n]
    other = voice(src, L2, 0, 0.050)[:n]
    zh = voice(src, Z1, 0, 0.065)
    song = voice(src, SONG, 42, 0.060)[:n]
    stereo = pan(a, song, 0.65, -0.25)
    yield "narrator-song", stereo, [a], None, song
    yield "narrator-song-mono", stereo.mean(axis=1), [a], None, song
    yield (
        "different-passage",
        pan(other, voice(src, SONG, 68, 0.065)[:n], -0.45, 0.65),
        [other],
        None,
        voice(src, SONG, 68, 0.065)[:n],
    )
    # Two different speakers share the dialogue bus of a stereo program; the
    # stereo cue alone cannot tell how many people are in that bus.
    yield (
        "two-dialogues-over-song",
        pan(a + other, song, 0.65, -0.25),
        [a, other],
        None,
        song,
    )
    ta = a.copy()
    tb = other.copy()
    ta[round(2.4 * RATE) :] = 0
    tb[: round(2.6 * RATE)] = 0
    yield "two-turns-over-song", pan(ta + tb, song, -0.55, 0.45), [ta, tb], None, song
    yield (
        "long-stereo-program",
        pan(np.tile(a + other, 3), np.tile(song, 3), 0.65, -0.25),
        [np.tile(a, 3), np.tile(other, 3)],
        None,
        np.tile(song, 3),
    )
    separate = [
        load_audio(stems / f"hdemucs_{part}_segment.wav").samples[:n]
        for part in ("vocals", "other", "drums", "bass")
    ]
    v, *inst = separate
    m = sum(inst)
    g = 0.055 / np.sqrt(np.mean((v + m) ** 2))
    v *= g
    m *= g
    yield "nightowl-narrator", pan(other, v + m, -0.6, 0.3), [other], v, m
    yield (
        "nightowl-overlapping-dialogue",
        pan(a + other, v + m, 0.6, -0.5),
        [a, other],
        v,
        m,
    )
    vox, music = recorded_stems(stems / FALCON)
    size = min(len(a), len(vox))
    vox = vox[:size]
    music = music[:size]
    a = a[:size]
    other = other[:size]
    zh = np.pad(zh, (0, max(0, size - len(zh))))[:size]
    gain = 0.065 / np.sqrt(np.mean((vox + music) ** 2))
    vox = vox * gain
    music = music * gain
    song = vox + music
    yield (
        "rock-vocal-forward",
        pan(a, 2.5 * vox + music, 0.65, -0.45),
        [a],
        2.5 * vox,
        music,
    )
    yield "rock-narrator", pan(a, song, -0.65, 0.45), [a], vox, music
    yield "rock-narrator-mono", a + song, [a], vox, music
    yield "rock-chinese", pan(zh, song, 0.7, -0.35), [zh], vox, music
    yield (
        "rock-two-speakers",
        pan(a, other, -0.60, 0.7) + song[:, None],
        [a, other],
        vox,
        music,
    )
    yield "rock-instrumental", pan(a, music, -0.65, 0.45), [a], None, music
    yield (
        "two-talkers-no-singer",
        pan(a, other, -0.60, 0.7) + music[:, None],
        [a, other],
        None,
        music,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("song_sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", type=Path)
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error("use a new output directory")
    prepare(args.song_sources)
    verify(args.sources, music=True)
    model = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=args.models_dir,
    )
    rows = {}
    for name, mix, refs, v, bed in scenes(args.sources, args.song_sources):
        if args.cases and name not in args.cases:
            continue
        folder = out / name
        folder.mkdir()
        gain = min(1.0, 0.85 / np.max(np.abs(mix)))
        mix = gain * mix
        refs = [x * gain for x in refs]
        bed = bed * gain
        v = v * gain if v is not None else None
        for label, signal in [
            ("mix", mix),
            ("bed", bed),
            ("singing", v),
            *[(f"speech_{i + 1}", x) for i, x in enumerate(refs)],
        ]:
            if signal is not None:
                sf.write(folder / (label + ".wav"), signal, RATE, subtype="FLOAT")
        proj = model.decompose(folder / "mix.wav", folder / "project")
        mid = mix if mix.ndim == 1 else mix.mean(axis=1)

        def read(kind, folder=folder, proj=proj):
            return [
                load_audio(folder / "project" / t.file).samples
                for t in proj.tracks
                if t.kind is kind
            ]

        sp = read(TrackKind.SPEECH)
        vs = read(TrackKind.MUSIC_VOCALS)
        bg = read(TrackKind.BACKGROUND)
        mu = read(TrackKind.MUSIC)
        *_, order = permutation_metrics(mid, sp, refs, compute_audio_metrics=False)

        def score(x, y):
            return round(si_sdr(x, y), 2)

        row = {
            "expected": len(refs),
            "speech": len(sp),
            "speech_db": [
                score(sp[i], r) if i < len(sp) else None
                for i, r in zip(order, refs, strict=True)
            ],
            "singing": len(vs),
            "singing_db": score(vs[0], v) if vs and v is not None else None,
            "music_db": score(mu[0], bed) if mu and v is not None else None,
            "song_db": score(sum(bg + vs), bed + (v if v is not None else 0))
            if bg or vs
            else None,
            "reconstruction_error": round(
                float(np.linalg.norm(mid - sum(sp + bg + vs)) / np.linalg.norm(mid)), 5
            ),
            "route": proj.metadata["separation_route"],
        }
        rows[name] = row
        print(name, row, flush=True)
        (out / "report.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
