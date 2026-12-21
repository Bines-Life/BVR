"""Discover an unexported song from two processing orders and repeated sung phrases."""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from ..timeline import merge_intervals
from .cinematic_projection import checked_part, sings
from .music_first_activity import _fit_music_stems
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores

ORIGIN = "soundtrack:cinematic_singer"


def _estimates(model, audio, rate):
    # Recurrent time context is bounded independently of program length.
    result = np.empty((2, len(audio)), np.float32)
    for start in range(0, len(audio), 4 * rate):
        end = min(len(audio), start + 4 * rate)
        lo, hi = max(0, start - 2 * rate), min(len(audio), end + 2 * rate)
        result[:, start:end] = model.separate(audio[lo:hi])[:, start - lo : end - lo]
    return result


def _proposals(engine, model, mix, vocal, background, tracks):
    r = engine.sample_rate
    dialogue, music = _estimates(model, mix, r)
    result = _fit_music_stems(music, *engine._music.separate(music, r))
    if result is None:
        return
    singer, bed, _ = result
    refs = []
    for lo in range(0, len(mix) - 3 * r + 1, 3 * r // 2):
        sl = slice(lo, lo + 3 * r)
        s = singer[sl]
        if (
            np.linalg.norm(s) < 0.10 * np.linalg.norm(mix[sl])
            or max(abs(correlation(s, x[sl])) for x in (dialogue, bed)) > 0.20
            or not sings(engine, s)
        ):
            continue
        refs.append((lo, engine._embedder.embed(normalize_level(s), r)))
    # Changing the order exposes bleed from different sources: Spleeter(film music)
    # and film music(Spleeter vocals). Require a second, nonoverlapping sung phrase.
    repeated = [
        lo
        for lo, v in refs
        if any(
            abs(lo - k) >= 3 * r
            and v @ w >= engine.config.music_first_speaker_similarity
            for k, w in refs
        )
    ]
    if not repeated:
        return
    _, reverse = _estimates(model, vocal, r)
    for lo in repeated:
        sl = slice(lo, lo + 3 * r)
        s, v, d = singer[sl], reverse[sl], dialogue[sl]
        if correlation(s, v) < 0.45:
            continue
        parts = {}
        for i, t in enumerate(tracks):
            y = checked_part(t[sl], s, v, d)
            if (
                y is not None
                and sings(engine, y)
                and all(sings(engine, half) for half in np.array_split(y, 2))
            ):
                parts[i] = y
        if not parts:
            continue
        bg = checked_part(background[sl], s, v, d)
        if bg is None:
            continue
        total = sum(parts.values(), start=bg)
        if not sings(engine, total):
            continue
        # Do not extend singing across a change of delivery in the same voice.
        if all(sings(engine, half) for half in np.array_split(total, 2)):
            yield lo, parts, bg, scores(engine, total)["singing"]


def recover_cinematic_singer(engine, state, mix, tracks, background, song):
    r = engine.sample_rate
    out = list(tracks)
    edited = []
    confidence = state.vocal_music_confidence
    if not (
        len(tracks) >= 2
        and state.music_intervals
        and state.route == "overlap_separation"
    ):
        return out, background, song, edited, confidence
    # The caller only opts in for projects with no exported singing. Do not run
    # the model over dialogue-only stretches in a mixed program.
    for start in range(0, len(mix), 48 * r):
        end = min(len(mix), start + 48 * r)
        if sum(overlap(start / r, end / r, a, b) for a, b in state.music_intervals) < 3:
            continue
        lo, hi = max(0, start - 12 * r), min(len(mix), end + 12 * r)
        if hi - lo < 6 * r or np.linalg.norm(background[lo:hi]) < 0.12 * np.linalg.norm(
            mix[lo:hi]
        ):
            continue
        if engine._cinematic is None:
            from ..separation.cinematic import CinematicSeparator

            engine._cinematic = CinematicSeparator(engine.models.cinematic)
        proposals = _proposals(
            engine,
            engine._cinematic,
            mix[lo:hi],
            state.vocals_scaled[lo:hi],
            background[lo:hi],
            [t.audio[lo:hi] for t in tracks],
        )
        for offset, parts, bg, score in sorted(proposals, key=lambda p: -p[3]):
            a = lo + offset
            b = a + len(bg)
            if not start <= a < end or any(
                overlap(a / r, b / r, x, y) for x, y in edited
            ):
                continue
            sl = slice(a, b)
            fade = np.ones(len(bg), np.float32)
            ramp = np.linspace(0, 1, max(2, round(0.025 * r)), dtype=np.float32)
            fade[: len(ramp)], fade[-len(ramp) :] = ramp, ramp[::-1]
            if not edited:
                background, song = background.copy(), song.copy()
            background[sl] -= bg * fade
            song[sl] += bg * fade
            for i, part in parts.items():
                if out[i] is tracks[i]:
                    out[i] = replace(
                        tracks[i],
                        audio=tracks[i].audio.copy(),
                        origins=(*tracks[i].origins, ORIGIN),
                    )
                out[i].audio[sl] -= part * fade
                song[sl] += part * fade
            edited.append((a / r, b / r))
            confidence = max(confidence, score)
    return out, background, song, merge_intervals(edited), confidence
