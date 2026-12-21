"""Move corroborated singing out of anonymous speech tracks without losing samples."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .context import _DecomposerContext
from .music_overlap import _blocks
from .stereo_validation import _simultaneous
from .sung_evidence import correlation, scores, sung_confidence
from .types import _SpeechCandidate


def _transferred(
    track: _SpeechCandidate, spans: list[tuple[float, float]], rate: int, fade_ms: float
):
    kept = track.audio.copy()
    clips = []
    moved = []
    for s, e, confidence in track.clips:
        head = s
        for a, b in spans:
            left, right = max(s, a), min(e, b)
            if right <= left:
                continue
            if head < left:
                clips.append((head, left, confidence))
            lo, hi = round(left * rate), round(right * rate)
            fade = min(round(fade_ms * rate / 1000), (hi - lo) // 2)
            gain = np.zeros(hi - lo, dtype=np.float32)
            if fade:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if left > s:
                    gain[:fade] = 1 - ramp
                    clips.append((left, left + fade / rate, confidence))
                if right < e:
                    gain[-fade:] = ramp
                    clips.append((right - fade / rate, right, confidence))
            kept[lo:hi] *= gain
            moved.append((left, right))
            head = right
        if head < e:
            clips.append((head, e, confidence))
    return (
        replace(track, audio=kept, clips=tuple(sorted(clips))),
        track.audio - kept,
        moved,
    )


def transfer_sung_tracks(
    engine: _DecomposerContext, tracks: list[_SpeechCandidate], residual: np.ndarray
) -> list[_SpeechCandidate]:
    state = engine._music_first_state
    rate = engine.sample_rate
    if (
        state is None
        or state.route.startswith("stereo_dialogue_over_")
        or len(tracks) < 2
        or engine.config.num_speakers != -1
        or engine.config.continuous_sepformer_stems
        or engine._semantic is None
        or engine._music is None
    ):
        return tracks
    accepted: dict[int, list[tuple[float, float]]] = {}
    conf = []
    for lo, hi, _, _ in _blocks(tracks, state, len(residual), rate):
        # Verify each core itself; singing solely in adjacent context cannot
        # justify transferring a spoken phrase from the same person's track.
        seg = slice(lo, hi)
        active = [
            (i, t.audio[seg])
            for i, t in enumerate(tracks)
            if any(e * rate > lo and s * rate < hi for s, e, _ in t.clips)
        ]
        if len(active) < 2:
            continue
        for i, c in active:
            if tracks[i].speaker_id:
                continue
            try:
                score = sung_confidence(engine, c)
                if not score:
                    continue
                if not any(
                    _simultaneous(c, x, rate)
                    and scores(engine, x)["speech"] >= 0.7
                    and abs(correlation(c, x)) < 0.3
                    for j, x in active
                    if i != j
                ):
                    continue
                # Leave out the other attributed speakers, then ask a separate
                # music model to recover the same sung waveform from this mix.
                target = residual[seg] + c
                v, bed = engine._music.separate(target, rate)
                if (
                    len(v) != len(c)
                    or len(bed) != len(c)
                    or correlation(v, c) < 0.68
                    or abs(correlation(bed, c)) > 0.35
                ):
                    continue
                if scores(engine, bed)["music"] < 0.45 or not sung_confidence(
                    engine, v
                ):
                    continue
            except (BvrError, RuntimeError, OSError, ValueError):
                continue
            accepted.setdefault(i, []).append((lo / rate, hi / rate))
            conf.append(score)
    if not accepted:
        return tracks
    # This is a transfer of existing audio. Background was already formed by
    # subtracting it, so leave background and every untouched speaker unchanged.
    song = _fade_regions(
        state.vocals_scaled,
        rate,
        state.vocal_music_intervals,
        fade_ms=engine.config.fade_ms,
    )
    output = []
    spans = []
    for i, t in enumerate(tracks):
        if i not in accepted:
            output.append(t)
            continue
        kept, moved, parts = _transferred(
            t, merge_intervals(accepted[i]), rate, engine.config.fade_ms
        )
        if not parts or (not kept.clips and np.any(kept.audio)):
            output.append(t)
            continue
        song += moved
        spans += parts
        if kept.clips:
            output.append(kept)
    if not spans:
        return tracks
    engine._music_first_state = replace(
        state,
        singing_rendered=song,
        transferred_singing_intervals=tuple(merge_intervals(spans)),
        vocal_music_intervals=tuple(
            merge_intervals([*state.vocal_music_intervals, *spans])
        ),
        vocal_music_confidence=max(state.vocal_music_confidence, float(np.mean(conf))),
    )
    return output
