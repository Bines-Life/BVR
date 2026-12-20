"""Recover classified dialogue that the subsequent overlap separator entirely omitted."""

from dataclasses import replace

import numpy as np

from ..audio import normalize_level
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .sung_evidence import scores
from .types import _MusicFirstState, _SpeechCandidate


def overlap(a, b, s, e):
    return max(0.0, min(b, e) - max(a, s))


def diarized_segments(engine, source):
    diarized = engine._diarizer.process(normalize_level(source), engine.sample_rate)
    return diarized.raw_segments or diarized.segments


def recover_background_turns(
    engine: _DecomposerContext,
    state: _MusicFirstState,
    tracks: list[_SpeechCandidate],
    mix: np.ndarray,
):
    r = engine.sample_rate
    if engine._diarizer is None:
        return tracks, [], ((), ())
    holes = []
    for s, e in state.speech_intervals:
        if (
            not 0.55 <= e - s <= 9
            or any(overlap(s, e, a, b) for t in tracks for a, b, _ in t.clips)
            or any(
                overlap(s, e, a, b)
                for a, b in (
                    *state.vocal_music_intervals,
                    *state.unclassified_intervals,
                )
            )
        ):
            continue
        sl = slice(round(s * r), round(e * r))
        x = state.vocals_scaled[sl]
        sem = scores(engine, x)
        if (
            sem["speech"] < 0.80
            or max(sem["music"], sem["singing"]) > 0.30
            or not engine._segmenter.segments(
                normalize_level(np.pad(x, (r // 4, r // 4))), r
            )
        ):
            continue
        holes.append((s, e))
    if not holes:
        return tracks, [], ((), ())

    dry = diarized_segments(engine, state.vocals_scaled)
    original = diarized_segments(engine, mix)
    out = list(tracks)
    spans = []
    anchors = []
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            if b - a < 0.48 or any(
                overlap(a, b, aa, bb) > 0.13
                for j, ot in enumerate(tracks)
                if i != j
                for aa, bb, _ in ot.clips
            ):
                continue
            z = t.audio[round(a * r) : round(b * r)]
            anchors.append((i, a, b, engine._embedder.embed(normalize_level(z), r)))
    for s, e in holes:
        votes = {
            k: sum(overlap(s, e, q.start, q.end) for q in dry if q.speaker == k)
            for k in {q.speaker for q in dry}
        }
        keys = sorted(votes, key=lambda k: votes[k], reverse=True)
        if (
            not keys
            or votes[keys[0]] < 0.60 * (e - s)
            or (len(keys) > 1 and votes[keys[1]] > 0.15 * (e - s))
        ):
            continue
        if max((overlap(s, e, q.start, q.end) for q in original), default=0) < 0.55 * (
            e - s
        ):
            continue
        sl = slice(round(s * r), round(e * r))
        z = state.vocals_scaled[sl]
        vec = engine._embedder.embed(normalize_level(z), r)
        owner_time = np.zeros(len(tracks))
        by_voice = np.full(len(tracks), -1.0)
        for i, a, b, other in anchors:
            owner_time[i] += sum(
                overlap(a, b, q.start, q.end) for q in dry if q.speaker == keys[0]
            )
            by_voice[i] = max(by_voice[i], float(vec @ other))
        idx = int(np.argmax(owner_time))
        oth = np.arange(len(tracks)) != idx
        if (
            owner_time[idx] < 0.60
            or np.any(owner_time[oth] > 0.25 * owner_time[idx])
            or by_voice[idx] < engine.config.music_first_speaker_similarity - 0.12
            or np.any(
                by_voice[oth] + engine.config.extraction_consistency_margin
                >= by_voice[idx]
            )
        ):
            continue
        old = out[idx]
        audio = old.audio.copy()
        audio[sl] = _fade_regions(
            z, r, [(0, len(z) / r)], fade_ms=engine.config.fade_ms
        )
        out[idx] = replace(
            old,
            audio=audio,
            clips=tuple(
                sorted((*old.clips, (s, e, min(1.0, float(votes[keys[0]] / (e - s))))))
            ),
            origins=tuple(
                dict.fromkeys((*old.origins, "diarization:recovered_background_turn"))
            ),
        )
        spans.append((s, e))
    return out, spans, (dry, original)
