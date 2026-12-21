"""Find a returning speaker's short word under singing without a word position or a count hint."""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .audio_ops import _fade_regions
from .soundtrack_cues import anchored_cues, spoken_cues
from .soundtrack_gaps import diarized_segments, overlap
from .soundtrack_interjection import _bursts
from .soundtrack_word_identity import returns_to_speaker
from .soundtrack_word_wave import local_word

ORIGIN = "soundtrack:returned_word"


def _returns(groups, cues, left, right, rate):
    for group in groups:
        for q in group:
            a, b = q.start, q.end
            if not (left - 0.08 <= a < b <= right + 0.08 and 0.16 <= b - a <= 1.2):
                continue
            if not any(
                z.speaker != q.speaker
                and overlap(left, right, z.start, z.end) > 0.12
                and overlap(a - 0.5, b + 0.5, z.start, z.end) > 0.15
                for z in group
            ):
                continue
            # Cluster numbers are local to each full-file view. Link to a
            # disjoint voiced cue separately in each one, never by numeric ID.
            disjoint = [
                c
                for c in cues
                if c.hi <= round(left * rate) or c.lo >= round(right * rate)
            ]
            known = anchored_cues(group, q.speaker, disjoint, rate)
            if known:
                yield a, b, known


def _compact_parts(engine, song, start, stop):
    rate = engine.sample_rate
    clip = song[round(start * rate) : round(stop * rate)]
    pair = engine._pair_separator.separate(clip)
    if pair is None or len(pair) != 2:
        return
    for i, lane in enumerate(pair):
        size = np.linalg.norm(lane)
        if size < 0.055 * np.linalg.norm(clip):
            continue
        for a, b in _bursts(lane, clip, rate):
            # A singer can have short syllables, too. This lane must account for
            # an isolated event, not the continuing melody throughout the window.
            span = slice(
                max(0, round((a - 0.16) * rate)),
                min(len(lane), round((b + 0.16) * rate)),
            )
            if np.linalg.norm(lane[span]) >= 0.86 * size and np.linalg.norm(
                lane[span]
            ) > 0.14 * np.linalg.norm(clip[span]):
                yield start + a - 0.04, start + b + 0.04, lane, pair[1 - i]


def _word(engine, start, end, lo, hi, window, mixture, lane, rival, tracks, known):
    r = engine.sample_rate
    s, h = round(start * r), round(end * r)
    a, b = max(lo, s - round(0.30 * r)), min(hi, h + round(0.30 * r))
    local = slice(a - lo, b - lo)
    core = slice(s - a, h - a)
    result = local_word(
        engine, window[local], mixture[a:b], lane[local], rival[local], core
    )
    if result is None:
        return None
    token, wave = result
    vec = lambda z: engine._embedder.embed(normalize_level(z), r)
    identity, other = vec(token), vec(rival[s - lo : h - lo])
    before = window[: max(0, s - lo - round(0.1 * r))]
    after = window[min(len(window), h - lo + round(0.1 * r)) :]
    singer = max((before, after), key=len)[: 2 * r]
    confirmed = set()
    for c in known:
        score = float(c.vector @ identity)
        if (
            score < 0.20
            or score - float(c.vector @ other)
            < engine.config.extraction_consistency_margin
        ):
            continue
        if returns_to_speaker(
            engine, token, tracks[c.owner].audio[c.lo : min(c.hi, c.lo + 5 * r)], singer
        ):
            confirmed.add(c.owner)
    return (confirmed.pop(), wave) if len(confirmed) == 1 else None


def recover_returning_words(engine, state, mix, tracks, song):
    if not any(h - s >= 0.8 for t in tracks for s, h, _ in t.clips) or any(
        m is None
        for m in (
            engine._pair_separator,
            engine._wideband,
            engine._diarizer,
            engine._extractor,
        )
    ):
        return tracks, song, []
    rate = engine.sample_rate
    groups = cues = None
    out = list(tracks)
    moved = []
    for left, right in state.vocal_music_intervals:
        if right - left < 1.6:
            continue
        for a in np.linspace(
            left,
            max(left, right - 8),
            max(1, int(np.ceil((right - left - 8) / 6.5)) + 1),
        ):
            b = min(a + 8, right)
            if any(overlap(a, b, s, h) > 0 for t in out for s, h, _ in t.clips):
                continue
            lo, hi = round(a * rate), round(b * rate)
            for s, h, lane, rival in _compact_parts(engine, song, a, b):
                if cues is None:
                    cues = spoken_cues(engine, tracks)
                if not cues:
                    return out, song, moved
                if groups is None:
                    groups = [
                        diarized_segments(engine, signal)
                        for signal in (mix, state.vocals_scaled)
                    ]
                matches = [
                    (l, u, cs)
                    for l, u, cs in _returns(groups, cues, a, b, rate)
                    if overlap(s, h, l, u) >= 0.10
                ]
                # Two incompatible assignments for the same burst are ambiguous,
                # irrespective of which view was processed first.
                if len({c.owner for _, _, cs in matches for c in cs}) != 1:
                    continue
                for l, u, known in matches:
                    start, end = max(s, a, l - 0.18), min(h, b, u + 0.18)
                    if any(overlap(start, end, v, w) > 0 for v, w in moved):
                        continue
                    answer = _word(
                        engine,
                        start,
                        end,
                        lo,
                        hi,
                        song[lo:hi],
                        mix,
                        lane,
                        rival,
                        out,
                        known,
                    )
                    if answer is None:
                        continue
                    i, wave = answer
                    sl = slice(round(start * rate), round(end * rate))
                    wave = _fade_regions(
                        wave,
                        rate,
                        [(0, len(wave) / rate)],
                        fade_ms=engine.config.fade_ms,
                    )
                    track = out[i]
                    audio = track.audio.copy()
                    audio[sl] += wave
                    if not moved:
                        song = song.copy()
                    song[sl] -= wave
                    out[i] = replace(
                        track,
                        audio=audio,
                        clips=tuple(sorted((*track.clips, (start, end, 0.85)))),
                        origins=tuple(dict.fromkeys((*track.origins, ORIGIN))),
                    )
                    moved.append((float(start), float(end)))
                    break
    return out, song, moved
