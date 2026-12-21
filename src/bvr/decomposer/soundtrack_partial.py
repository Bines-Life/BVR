"""Return residual words to an established turn only when two vocal views agree."""

from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from ..audio import normalize_level
from .audio_ops import _fade_regions
from .music_first_activity import _fit_music_stems
from .soundtrack_cues import voice_activity
from .soundtrack_gaps import overlap
from .soundtrack_reference_check import confirms_neighbor
from .sung_evidence import correlation, scores


def _common_wave(remaining, independent):
    spectrum = lambda z: stft(z, nperseg=512, noverlap=384)[2]
    a, b = map(spectrum, (remaining, independent))
    mask = np.clip((b * a.conj()).real / (abs(a) ** 2 + 1e-12), 0, 1)
    return istft(a * mask, nperseg=512, noverlap=384)[1][: len(remaining)].astype(
        "float32"
    )


def _dominant(segs, a, b):
    votes = {}
    for q in segs:
        votes[q.speaker] = votes.get(q.speaker, 0.0) + overlap(a, b, q.start, q.end)
    order = sorted(votes, key=votes.get, reverse=True)
    if (
        not order
        or votes[order[0]] < min(0.35, 0.52 * (b - a))
        or (len(order) > 1 and votes[order[1]] > 0.12 * (b - a))
    ):
        return None
    return order[0]


def _clips(prior, extra):
    # Keep existing confidence values and insert only the previously uncovered samples.
    spans = list(prior)
    for a, b in extra:
        pending = [(a, b)]
        for l, h, _ in prior:
            pending = [
                (s, e)
                for u, v in pending
                for s, e in [(u, min(l, v)), (max(h, u), v)]
                if e > s
            ]
        spans.extend((s, e, 0.85) for s, e in pending)
    return tuple(sorted(spans))


def complete_partial_turns(engine, state, mix, tracks, diar, song):
    r = engine.sample_rate
    dry, original = diar
    if not dry or engine._music is None:
        return tracks, []
    total = sum((t.audio for t in tracks), start=np.zeros_like(mix))
    left = state.vocals_scaled - song - total
    bg = mix - song - total
    fitted = _fit_music_stems(bg, *engine._music.separate(bg, r))
    if fitted is None:
        return tracks, []
    repeat = fitted[0]
    out = list(tracks)
    edits = []
    slc = lambda a, b: slice(round(a * r), round(b * r))
    emb = lambda z: engine._embedder.embed(normalize_level(z), r)
    anchors = []
    for i, t in enumerate(tracks):
        for a, b, _ in t.clips:
            sl = slc(a, b)
            y = t.audio[sl]
            v = state.vocals_scaled[sl]
            if (
                b - a < 0.40
                or correlation(y, v) < 0.78
                or np.linalg.norm(y) < 0.52 * np.linalg.norm(v)
            ):
                continue
            k = _dominant(dry, a, b)
            j = _dominant(original, a, b)
            if k is not None and j is not None:
                anchors.append((i, a, b, k, j, emb(y)))
    for q in dry:
        a, b = q.start, min(q.end, len(mix) / r)
        sl = slc(a, b)
        if not 0.50 <= b - a <= 8 or _dominant(dry, a, b) != q.speaker:
            continue
        if any(overlap(a, b, s, e) > 0 for s, e in edits):
            continue
        if any(
            overlap(a, b, s, e) > 0
            for s, e in (*state.vocal_music_intervals, *state.unclassified_intervals)
        ):
            continue
        if sum(overlap(a, b, s, e) for s, e in state.speech_intervals) < 0.8 * (b - a):
            continue
        j = _dominant(original, a, b)
        if j is None or sum(
            overlap(a, b, s.start, s.end) for s in original if s.speaker == j
        ) < 0.72 * (b - a):
            continue
        # Align to the full-program STFT grid but allocate only one short turn.
        first = max(0, (sl.start - 512) // 128 * 128)
        last = min(len(left), (sl.stop + 512 + 127) // 128 * 128)
        z = _common_wave(left[first:last], repeat[first:last])[
            sl.start - first : sl.stop - first
        ]
        v = state.vocals_scaled[sl]
        if (
            np.linalg.norm(z) < 0.24 * np.linalg.norm(v)
            or correlation(repeat[sl], left[sl]) < 0.78
        ):
            continue
        sem = scores(engine, z)
        if sem["speech"] < 0.85 or max(sem["music"], sem["singing"]) > 0.32:
            continue
        vz, vr = emb(z), emb(repeat[sl])
        votes = np.full((2, len(tracks)), -1.0)
        examples = {}
        local = set()
        for i, s, e, k, m, w in anchors:
            if max(s - b, a - e, 0) < 1.2 and (k, m) == (q.speaker, j):
                local.add(i)
            if (e <= a or s >= b) and (i not in examples or vz @ w > examples[i][0]):
                examples[i] = (vz @ w, tracks[i].audio[slc(s, e)])
            votes[:, i] = np.maximum(votes[:, i], (vz @ w, vr @ w))
        leaders = votes.argmax(axis=1)
        i = int(leaders[0])
        oth = np.arange(len(tracks)) != i
        if i not in local or leaders[1] != i or np.min(votes[:, i]) < 0.30:
            continue
        close = np.flatnonzero(
            oth
            & np.any(
                votes + engine.config.extraction_consistency_margin > votes[:, i, None],
                axis=0,
            )
        )
        used_remix = False
        if len(close):
            if len(close) != 1 or i not in examples or close[0] not in examples:
                continue
            used_remix = confirms_neighbor(
                engine, z, examples[i][1], examples[close[0]][1]
            )
            if not used_remix:
                continue
        voiced = voice_activity(engine, z)
        if not voiced:
            continue
        audio = out[i].audio.copy()
        audio[sl] += _fade_regions(z, r, voiced, fade_ms=engine.config.fade_ms)
        added = [(a + s, a + e) for s, e in voiced]
        out[i] = replace(
            out[i],
            audio=audio,
            clips=_clips(out[i].clips, added),
            origins=tuple(
                dict.fromkeys(
                    (
                        *out[i].origins,
                        "spleeter:confirmed_residual_words",
                        *(("voxlock:residual_owner_check",) if used_remix else ()),
                    )
                )
            ),
        )
        edits.extend(added)
    return out, edits
