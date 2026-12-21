"""Check unlabelled singing that was exported inside the dialogue tracks."""

from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .soundtrack_consensus import consensus_turn
from .soundtrack_cues import spoken_cues, voice_activity
from .soundtrack_pair import competing_song
from .sung_evidence import correlation


def find_missed_song(engine, state, mix, tracks, song):
    rate = engine.sample_rate
    if len(tracks) < 2:
        return tracks, song, [], [], 0.0
    out = list(tracks)
    accepted = []
    activity = []
    confidence = []
    cues = None
    for a, b in merge_intervals(state.speech_intervals, max_gap_seconds=0.18):
        for l, h in pairwise(np.linspace(a, b, ceil((b - a) / 8) + 1)):
            if h - l < 2.5 or not any(
                min(h, f.end) > max(l, f.start)
                and dict(f.scores).get("singing", 0) > 0.04
                and dict(f.scores).get("music", 0) > 0.65
                for f in state.mixture_frames
            ):
                continue
            lo, hi = round(l * rate), round(h * rate)
            sl = slice(lo, hi)
            v = state.vocals_scaled[sl]
            active = [
                i
                for i, t in enumerate(out)
                if np.linalg.norm(t.audio[sl]) > 0.12 * np.linalg.norm(v)
            ]
            if not 2 <= len(active) <= 3:
                continue
            if cues is None:
                cues = spoken_cues(engine, tracks)
            result = consensus_turn(engine, mix, v, lo, hi, cues, known_song=False)
            if result is None:
                continue
            owner, voice, singer, score = result
            if owner not in active:
                continue
            moved = [
                _fade_regions(
                    competing_song(out[i].audio[sl], voice, singer),
                    rate,
                    [(0, len(v) / rate)],
                    fade_ms=engine.config.fade_ms,
                )
                for i in active
            ]
            transfer = sum(moved)
            if (
                np.linalg.norm(transfer) < 0.15 * np.linalg.norm(v)
                or correlation(transfer, singer) < 0.78
                or abs(correlation(transfer, voice)) > 0.28
            ):
                continue
            for i, z in zip(active, moved, strict=True):
                audio = out[i].audio.copy()
                audio[sl] -= z
                origins = [*out[i].origins, "soundtrack:role_consensus"]
                if (
                    i != owner
                    and not out[i].speaker_id
                    and correlation(out[i].audio[sl], singer) > 0.93
                    and abs(correlation(out[i].audio[sl], voice)) < 0.15
                    and np.linalg.norm(audio) < 0.15 * np.linalg.norm(out[i].audio)
                ):
                    # This entire track followed the verified singer. Keep it if
                    # even a quiet but independent turn exists outside this passage.
                    outside = audio.copy()
                    outside[sl] = 0
                    if np.linalg.norm(outside) < 0.025 * np.linalg.norm(
                        out[i].audio
                    ) and not voice_activity(engine, outside):
                        origins.append("soundtrack:only_singer")
                out[i] = replace(
                    out[i],
                    audio=audio,
                    origins=tuple(dict.fromkeys(origins)),
                )
            song[sl] += transfer
            accepted.append((float(l), float(h)))
            confidence.append(score * (h - l))
            activity.extend(
                (float(l + s), float(l + e))
                for s, e in _frame_activity_intervals(transfer, rate)
            )
    return (
        out,
        song,
        accepted,
        activity,
        sum(confidence) / max(1e-9, sum(b - a for a, b in accepted)),
    )
