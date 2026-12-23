"""Stress the local repair with Mandarin dialogue, a music bed and incomplete input clips."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mandarin_fragments import check_sources
from mandarin_soundtracks import PAIRS, RATE, _read, _utterance

from bvr.decomposer.music_first_activity import _fit_music_stems
from bvr.decomposer.soundtrack_faint import restore_faint_turns
from bvr.decomposer.types import _SpeechCandidate


def cases(root):
    check_sources(root / "aishell", False)
    gain = lambda z, amp: z * (amp / max(1.0e-8, np.sqrt(np.mean(z * z))))
    for i, (case, utterance, _, singer, digest) in enumerate(PAIRS):
        a = gain(_utterance(root / "aishell" / (utterance + ".wav")), 0.075)
        other = gain(
            _utterance(root / "aishell" / (PAIRS[(i + 1) % len(PAIRS)][1] + ".wav")),
            0.075,
        )
        path = root / (singer + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"wrong recording: {path}")
        backing, karaoke = _read(path).T
        n = min(len(a), round(2.5 * RATE))
        start = 2 * RATE
        length = start + n + 2 * RATE
        middle = n // 2
        word = slice(
            start + middle - round(0.22 * RATE), start + middle + round(0.22 * RATE)
        )
        size = word.stop - word.start
        for role, insert in [
            ("same", a[middle - size // 2 : middle + size // 2]),
            ("different", other[RATE : RATE + size]),
            ("sung", gain(karaoke[RATE : RATE + size], 0.075)),
            ("pause", np.zeros(size)),
        ]:
            refs = np.zeros((3, length), np.float32)
            refs[0, start : start + n] = a[:n]
            refs[1] = gain(np.resize(backing, length), 0.07)
            refs[0, word] = 0
            refs[0 if role == "same" else 2, word] = insert
            yield case + "-" + role, refs, word, (start, start + n)
            if role == "same":
                for scale, tag in [(0.1, "soft"), (0.01, "thin")]:
                    quiet = refs.copy()
                    quiet[1] *= scale
                    yield case + "-" + tag, quiet, word, (start, start + n)
                    yield (
                        case + "-" + tag + "-complete",
                        quiet,
                        word,
                        (start, start + n),
                    )


def probe(engine, root, *, selected=None):
    rows = {}
    for name, refs, word, (lo, hi) in cases(root):
        if selected is not None and name not in selected:
            continue
        mix = refs.sum(0)
        fitted = _fit_music_stems(mix, *engine._music.separate(mix, RATE))
        assert fitted is not None
        voice = fitted[0]
        clips = [
            ((lo + round(0.15 * RATE)) / RATE, (lo + round(0.59 * RATE)) / RATE, 0.9),
            ((hi - round(0.57 * RATE)) / RATE, (hi - round(0.13 * RATE)) / RATE, 0.9),
        ]
        old = np.zeros_like(mix)
        for a, b, _ in clips:
            sub = slice(round(a * RATE), round(b * RATE))
            old[sub] = refs[0, sub] if name.endswith("-complete") else 0.65 * voice[sub]
        t = _SpeechCandidate(old, tuple(clips), np.zeros(1), 0.9, ())
        state = SimpleNamespace(vocal_music_intervals=(), unclassified_intervals=())
        raw = [SimpleNamespace(start=lo / RATE, end=hi / RATE, speaker=0)]
        # Force an upstream diarizer merge even for an interruption. References
        # also define the already-complete control; no speaker cues reach the repair.
        new, edits = restore_faint_turns(
            engine, state, mix, [t], (raw, raw), np.zeros_like(mix)
        )
        delta = new[0].audio - old
        # Score the existing clips separately from the intentionally unowned gap.
        owned = old != 0
        fit = lambda sl, data=refs, change=delta: np.linalg.lstsq(
            data[:, sl].T, change[sl], rcond=None
        )[0]
        inside = fit(owned)
        rows[name] = {
            "edited": bool(edits),
            "added_spoken": float(inside[0]),
            "added_backing": float(inside[1]),
            "backing_to_spoken_added_rms": float(
                np.linalg.norm(inside[1] * refs[1, owned])
                / max(1e-10, np.linalg.norm(inside[0] * refs[0, owned]))
            ),
            "gap_intruder": float(fit(word)[2]),
            "unowned_peak": float(np.max(abs(delta[~owned]))),
            "change_relative": float(
                np.linalg.norm(delta) / max(1e-8, np.linalg.norm(old))
            ),
        }
        print(name, rows[name], flush=True)
    return rows


if __name__ == "__main__":
    from bvr import Decomposer, DecompositionConfig

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--models-dir", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("use a new output file")
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=args.models_dir,
    )
    args.output.write_text(json.dumps(probe(engine, args.sources), indent=2) + "\n")
