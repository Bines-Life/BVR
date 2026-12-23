"""Localize and verify residual dialogue after a previously verified spoken transfer."""

from dataclasses import replace

from ..audio import normalize_level
from .audio_ops import _fade_regions
from .soundtrack_copy_wave import conform_to_song, corroborated
from .soundtrack_cues import anchored_cues, spoken_cues
from .soundtrack_gaps import diarized_segments, overlap
from .sung_evidence import correlation

ORIGIN = "soundtrack:residual_copy"


def _events(dry, wet, cues, start, stop, rate):
    def inside(z):
        return start <= z.start < z.end <= stop and 0.32 <= z.end - z.start <= 1.6

    for q in dry:
        if not inside(q) or not anchored_cues(dry, q.speaker, cues, rate):
            continue
        if not any(
            z.speaker != q.speaker and overlap(q.start, q.end, z.start, z.end) >= 0.3
            for z in dry
        ):
            continue
        if any(
            inside(z)
            and overlap(q.start, q.end, z.start, z.end)
            >= 0.65 * max(q.end - q.start, z.end - z.start)
            and anchored_cues(wet, z.speaker, cues, rate)
            for z in wet
        ):
            yield q.start, q.end


def _estimate(engine, prior, song, wet, core, own, others):
    def affinity(z):
        vec = engine._embedder.embed(normalize_level(z), engine.sample_rate)
        # Two separate clean turns must support the same owner; a different
        # existing talker must not be as plausible as that second vote.
        votes = sorted((float(c.vector @ vec) for c in own), reverse=True)
        return votes[1], max((float(c.vector @ vec) for c in others), default=-1.0)

    lanes = []
    for count, model in ((2, engine._pair_separator), (3, engine._wideband)):
        outputs = model.separate(song)
        if outputs is None or len(outputs) != count:
            return None
        scores = [affinity(z[core]) for z in outputs]
        i = max(range(len(outputs)), key=lambda j: scores[j][0])
        rival_vote = max(v[0] for j, v in enumerate(scores) if j != i)
        if (
            scores[i][0] < 0.30
            or scores[i][0] - max(rival_vote, scores[i][1])
            < engine.config.extraction_consistency_margin
        ):
            return None
        lanes.append(outputs[i])
        if len(lanes) == 1:
            rival = outputs[1 - i]
    target = (lanes[0] + lanes[1]) * 0.5
    if correlation(lanes[0][core], lanes[1][core]) < 0.70 or not corroborated(
        prior[core], song[core], rival[core], engine.sample_rate
    ):
        return None
    delta = conform_to_song(prior, song, wet, target, rival)[core]
    match, other = affinity(delta)
    if (
        match < engine.config.music_first_speaker_similarity - 0.12
        or match - other < engine.config.extraction_consistency_margin
        or correlation(delta, target[core]) - correlation(delta, rival[core]) < 0.18
    ):
        return None
    return delta


def restore_residual_copy(engine, state, mix, tracks, song):
    eligible = [
        i for i, t in enumerate(tracks) if "soundtrack:verified_repeat" in t.origins
    ]
    if not eligible or any(
        m is None for m in (engine._diarizer, engine._pair_separator, engine._wideband)
    ):
        return tracks, song, []
    rate = engine.sample_rate
    regions = [
        (a, b)
        for a, b in state.vocal_music_intervals
        if any(
            overlap(a, b, s, h) > 0.32 for i in eligible for s, h, _ in tracks[i].clips
        )
    ]
    if not regions:
        return tracks, song, []
    cues = [
        c
        for c in spoken_cues(engine, tracks)
        if not any(overlap(a, b, c.lo / rate, c.hi / rate) for a, b in regions)
    ]
    owners = {}
    for i in eligible:
        own = []
        for c in cues:
            if c.owner == i and all(c.hi <= d.lo or c.lo >= d.hi for d in own):
                own.append(c)
        if len(own) >= 2:
            owners[i] = own
    if not owners:
        return tracks, song, []
    # Keep other turns as identity anchors. Diarize each full-file view only
    # once even when the same film has several candidate passages.
    dry, wet = state.vocals_scaled.copy(), mix.copy()
    for a, b in regions:
        sl = slice(round(a * rate), round(b * rate))
        dry[sl] = song[sl]
        for t in tracks:
            wet[sl] -= t.audio[sl]
    groups = diarized_segments(engine, dry), diarized_segments(engine, wet)
    moves = []
    out = list(tracks)
    for a, b in regions:
        lo, hi = round(a * rate), round(b * rate)
        for i, own in owners.items():
            for s, h in _events(*groups, own, a, b, rate):
                if not any(l <= s < h <= u for l, u, _ in out[i].clips) or any(
                    overlap(s, h, l, u) for l, u in moves
                ):
                    continue
                if any(
                    overlap(s, h, l, u)
                    for j, t in enumerate(tracks)
                    if j != i
                    for l, u, _ in t.clips
                ):
                    continue
                start, end = round(s * rate), round(h * rate)
                l, u = (
                    max(lo, start - round(0.4 * rate)),
                    min(hi, end + round(0.4 * rate)),
                )
                core = slice(start - l, end - l)
                delta = _estimate(
                    engine,
                    out[i].audio[l:u],
                    song[l:u],
                    wet[l:u],
                    core,
                    own,
                    [c for c in cues if c.owner != i and (c.hi <= lo or c.lo >= hi)],
                )
                if delta is None:
                    continue
                delta = _fade_regions(
                    delta, rate, [(0, len(delta) / rate)], fade_ms=engine.config.fade_ms
                )
                audio = out[i].audio.copy()
                audio[start:end] += delta
                if not moves:
                    song = song.copy()
                song[start:end] -= delta
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
                )
                moves.append((s, h))
    return out, song, moves
