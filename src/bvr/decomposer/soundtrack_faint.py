"""Return faint dialogue from background inside already established speaker clips."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import istft, stft

from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .soundtrack_gaps import diarized_segments, overlap
from .sung_evidence import correlation, scores

ORIGIN = "soundtrack:confirmed_faint_turn"


def _matched_lane(lanes, old, anchors):
    if lanes is None or len(lanes) < 2:
        return None
    matches = np.array([[correlation(z[sl], old[sl]) for sl in anchors] for z in lanes])
    # An almost silent copy can have perfect cosine similarity. It cannot
    # account for even the attenuated signal already present on this track.
    explained = np.array(
        [
            [
                float(z[sl] @ old[sl]) / max(1e-10, float(old[sl] @ old[sl]))
                for sl in anchors
            ]
            for z in lanes
        ]
    )
    matches *= np.clip(explained / 0.6, 0, 1)
    winner = int(matches.mean(axis=1).argmax())
    others = np.delete(matches, winner, axis=0).max(axis=0)
    if np.any(matches[winner] < 0.48) or np.any(matches[winner] - others < 0.20):
        return None
    return lanes[winner]


def _shared_residual(two, three, prior, background):
    def spec(z):
        return stft(z, nperseg=512, noverlap=384)[2]

    # Both estimates must be in phase with each other and with the residual.
    # Project onto the residual itself to keep its timing and bound the transfer.
    old = spec(prior)
    a = spec(two) - old
    b = spec(three) - old
    x = spec(background)
    smooth = lambda z: uniform_filter(z, size=(3, 5), mode="nearest")
    power = np.maximum(1.0e-13, smooth(abs(x) ** 2))
    agreement = smooth((a * b.conj()).real) / np.sqrt(
        np.maximum(1.0e-18, smooth(abs(a) ** 2) * smooth(abs(b) ** 2))
    )
    ga, gb = [smooth((v * x.conj()).real) / power for v in (a, b)]
    evidence = np.clip((agreement - 0.4) / 0.45, 0, 1) * np.clip(
        np.minimum(ga, gb) / 0.13, 0, 1
    )
    mask = np.clip((ga + gb) / 2, 0, 1) * evidence
    return istft(x * mask, nperseg=512, noverlap=384)[1][: len(prior)].astype("float32")


def _proposals(state, tracks, mix, segments, r):
    for q in segments:
        a, b = max(0, q.start), min(len(mix) / r, q.end)
        if not 1.0 <= b - a <= 6 or any(
            overlap(a, b, s, h) > 0
            for s, h in (*state.vocal_music_intervals, *state.unclassified_intervals)
        ):
            continue
        if any(
            z.speaker != q.speaker and overlap(a, b, z.start, z.end) > 0.05
            for z in segments
        ):
            continue
        sl = slice(round(a * r), round(b * r))
        eligible = []
        for i, t in enumerate(tracks):
            anchors = merge_intervals(
                [
                    (max(a, s), min(b, h))
                    for s, h, _ in t.clips
                    if overlap(a, b, s, h) >= 0.18
                ]
            )
            if len(anchors) >= 2 and all(y - x <= 0.90 for x, y in anchors):
                eligible.append((i, anchors))
        if len(eligible) != 1:
            continue
        i, anchors = eligible[0]
        old = tracks[i].audio[sl]
        power = np.linalg.norm(old)
        if not 0.05 * np.linalg.norm(mix[sl]) < power < 0.52 * np.linalg.norm(mix[sl]):
            continue
        if any(
            np.linalg.norm(t.audio[sl]) > 0.08 * power
            for j, t in enumerate(tracks)
            if j != i
        ):
            continue
        yield i, a, b, anchors


def restore_faint_turns(engine, state, mix, tracks, diar, song):
    r = engine.sample_rate
    out = list(tracks)
    moved = []
    if (
        engine._pair_separator is None
        or engine._wideband is None
        or engine._diarizer is None
        or not any(
            sum(0.18 <= b - a <= 0.90 for a, b, _ in t.clips) >= 2 for t in tracks
        )
    ):
        return tracks, moved
    original = diar[1] or diarized_segments(engine, mix)
    for i, a, b, anchors in _proposals(state, tracks, mix, original, r):
        if any(overlap(a, b, s, h) > 0 for s, h in moved):
            continue
        # Separate the unmodified mixture, with enough surrounding sound for the
        # models to follow the voice. Agreement about the anchors does not
        # establish who owns the missing syllables between them.
        pad = min(2.5, b - a)
        lo = max(0, round((a - pad) * r))
        hi = min(len(mix), round((b + pad) * r))
        sl = slice(round(a * r), round(b * r))
        core = slice(sl.start - lo, sl.stop - lo)
        block = mix[lo:hi]
        prior = tracks[i].audio[lo:hi]
        refs = [slice(round(s * r) - lo, round(h * r) - lo) for s, h in anchors]
        aa = _matched_lane(engine._pair_separator.separate(block), prior, refs)
        if aa is None:
            continue
        bb = _matched_lane(engine._wideband.separate(block), prior, refs)
        if (
            bb is None
            or correlation(aa[core], bb[core]) < 0.75
            or np.linalg.norm(prior[core]) > 0.77 * np.linalg.norm(bb[core])
        ):
            continue
        if not all(
            (tag := scores(engine, y[core]))["speech"] > 0.80
            and max(tag["singing"], tag["music"]) < 0.40
            for y in (aa, bb)
        ):
            continue
        background = (
            block
            - song[lo:hi]
            - sum((t.audio[lo:hi] for t in tracks), start=np.zeros_like(block))
        )
        delta = _shared_residual(aa, bb, prior, background)[core]
        updated = out[i].audio.copy()
        spans = []
        for start, end in anchors:
            region = slice(round(start * r), round(end * r))
            current = tracks[i].audio[region]
            extra = delta[region.start - sl.start : region.stop - sl.start].copy()
            # A diarizer may span a change of voice. Never fill an unowned gap,
            # including silence inside an exported clip, from the flanks alone.
            extra[current == 0] = 0
            if np.linalg.norm(extra) <= 0.14 * np.linalg.norm(current):
                continue
            updated[region] += _fade_regions(
                extra, r, [(0, len(extra) / r)], fade_ms=engine.config.fade_ms
            )
            spans.append((start, end))
        if spans:
            out[i] = replace(
                out[i],
                audio=updated,
                origins=tuple(dict.fromkeys((*out[i].origins, ORIGIN))),
            )
            moved.extend(spans)
    return out, moved
