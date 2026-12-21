"""Remove singing from established speaker tracks using independent in-file role references."""

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..audio import normalize_level
from ..timeline import merge_intervals
from .audio_ops import _frame_activity_intervals
from .soundtrack_cues import spoken_cues
from .soundtrack_gaps import overlap
from .sung_evidence import correlation, scores
from .sung_transfer_wave import shared_singer, split_with_roles, sung_parts

ORIGIN = "soundtrack:sung_component"


def confirmed_singer(engine, prior, vocal, reader, singer):
    r = engine.sample_rate
    norm = np.linalg.norm
    if min(norm(prior), norm(vocal), norm(reader), norm(singer)) < 1e-6:
        return None
    vec = lambda z: engine._embedder.embed(normalize_level(z), r)
    a, b = vec(reader), vec(singer)
    roles = []
    for source in (prior, vocal):
        for alternate, model in enumerate((engine._pair_separator, engine._wideband)):
            result = split_with_roles(engine, source, reader, singer, model, alternate)
            if result is None:
                return None
            u, v = result
            if (
                min(norm(u), norm(v)) < 0.10 * norm(source)
                or abs(correlation(u, v)) > 0.45
            ):
                return None
            if (
                roles
                and min(correlation(roles[0][i], q) for i, q in enumerate(result))
                < 0.60
            ):
                return None
            roles.append(result)
    for u, v in (roles[0], roles[-1]):
        d, s = vec(u), vec(v)
        if (
            min(d @ a, s @ b) < 0.24
            or min(d @ (a - b), s @ (b - a))
            < engine.config.extraction_consistency_margin
        ):
            return None
    part = shared_singer(prior, roles)
    if norm(part) < 0.12 * norm(prior):
        return None
    part = sung_parts(engine, part)
    if norm(part) < 0.07 * norm(prior):
        return None
    # Recheck the actual component, not just the blind model's cleaner proxy.
    v = vec(part)
    other = prior - part
    if (
        v @ b < 0.24
        or v @ (b - a) < engine.config.extraction_consistency_margin
        or correlation(other, roles[0][0]) < correlation(prior, roles[0][0])
    ):
        return None
    return part


def remove_sung_components(engine, state, tracks, song):
    rate = engine.sample_rate
    spans = state.vocal_music_intervals
    if not spans or engine._pair_separator is None or engine._wideband is None:
        return tracks, song, []
    refs = []
    for a, b in spans:
        if b - a < 1.2:
            continue
        lo, hi = round(a * rate), round(b * rate)
        p = song[lo:hi]
        if (
            not len(p)
            or np.linalg.norm(p) < 1e-6
            or any(
                np.linalg.norm(t.audio[lo:hi]) > 0.12 * np.linalg.norm(p)
                for t in tracks
            )
        ):
            continue
        refs.append((a, b, p[: 5 * rate]))
    if not refs:
        return tracks, song, []
    out = list(tracks)
    moves = []
    cues = None
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            neighbors = [(s, h, z) for s, h, z in refs if max(s - b, a - h) <= 2.5]
            if (
                not neighbors
                or b - a < 1.35
                or any(overlap(a, b, s, h) for s, h in spans)
            ):
                continue
            if cues is None:
                cues = spoken_cues(engine, tracks)
            known = [
                c
                for c in cues
                if c.owner == i and (c.hi <= round(a * rate) or c.lo >= round(b * rate))
            ]
            if not known:
                continue
            c = max(known, key=lambda c: c.hi - c.lo)
            reader = t.audio[c.lo : min(c.hi, c.lo + 5 * rate)]
            _, _, singer = min(neighbors, key=lambda q: max(q[0] - b, a - q[1]))
            tag = scores(engine, singer)
            if tag["speech"] > 0.75 and tag["singing"] < 0.15:
                continue
            for l, h in pairwise(np.linspace(a, b, ceil((b - a) / 5) + 1)):
                if h - l < 1.35:
                    continue
                sl = slice(round(l * rate), round(h * rate))
                moved = confirmed_singer(
                    engine, out[i].audio[sl], state.vocals_scaled[sl], reader, singer
                )
                if moved is None:
                    continue
                active = _frame_activity_intervals(moved, rate)
                if not active:
                    continue
                if not moves:
                    song = song.copy()
                audio = out[i].audio.copy() if out[i] is t else out[i].audio
                audio[sl] -= moved
                song[sl] += moved
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
                )
                moves.extend((float(l + s), float(l + e)) for s, e in active)
    return out, song, merge_intervals(moves)
