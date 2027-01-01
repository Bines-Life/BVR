"""Late anonymous-speaker review. Thresholds here apply ONLY to final, multi-turn profiles
from ERes2Net-Base and WeSpeaker R34-LM, in that order, not to raw window centroids.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, pairwise

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from ..audio import normalize_level
from ..errors import BvrError
from ..timeline import RenderMode, TrackKind
from .types import _RenderedTrack

MERGE_FLOOR = (0.65, 0.50)
SPLIT_CEILING = (0.45, 0.35)
_MODELS = ("eres2net_base", "wespeaker_en_r34_lm")
_MIN_TURNS = 3
_MAX_TURNS = 24


def model_vectors(nets, audio, rate):
    """Zero-padding unequal model dimensions does not change any within-model cosine."""
    vectors = [net(audio, rate) for net in nets]
    if not vectors or any(
        not isinstance(v, np.ndarray)
        or np.ma.isMaskedArray(v)
        or v.ndim != 1
        or v.size == 0
        or v.dtype.kind not in "fiu"
        or not np.isfinite(v).all()
        for v in vectors
    ):
        raise ValueError("复核模型未返回有效的一维声纹向量")
    size = max(map(len, vectors))
    return np.stack([np.pad(v, (0, size - len(v))) for v in vectors])


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


@dataclass(frozen=True)
class Profile:
    turns: np.ndarray  # turns x models x dimension
    center: np.ndarray


def profile(turns, weights):
    turns = _unit(np.asarray(turns, dtype=np.float64))
    return Profile(turns, _unit(np.average(turns, axis=0, weights=weights)))


def _to_center(turns, center):
    return np.einsum("tmd,md->tm", turns, center)


def pair_evidence(a, b):
    ab, ba = _to_center(a.turns, b.center), _to_center(b.turns, a.center)
    # A single copied or loud phrase is not enough: both sides need multiple supporting turns.
    votes = [np.all(v >= (0.47, 0.32), axis=1) for v in (ab, ba)]
    # Give each direction up to four independent votes. Long tracks typically contain
    # more short/degraded turns; still require at least a third of *all* turns on each side.
    supported = all(v.sum() >= min(4, (len(v) + 1) // 2) for v in votes)
    return (
        np.sum(a.center * b.center, axis=1),
        supported and all(v.sum() >= 2 for v in votes),
        min(float(v.mean()) for v in votes),
    )


def passes_pair(evidence, floors=MERGE_FLOOR):
    sims, supported, fraction = evidence
    return bool(np.all(sims >= floors) and supported and fraction >= 1 / 3)


def split_labels(turns, weights):
    """Require two models to partition the same independent turns identically, and
    every turn to identify its group without contributing to its own comparison template.
    """
    if len(turns) < 2 * _MIN_TURNS:
        return None
    turns = _unit(turns)
    group = None
    for axis in range(2):
        matrix = turns[:, axis]
        dist = np.clip(1 - matrix @ matrix.T, 0, 2)
        z = linkage(squareform(dist, checks=False), "average")
        labels = fcluster(z, 2, criterion="maxclust")
        labels = labels != labels[0]
        if min(int(labels.sum()), int((~labels).sum())) < _MIN_TURNS:
            return None
        if group is not None and not np.array_equal(labels, group):
            return None
        group = labels
    assert group is not None
    a, b = (profile(turns[group == k], weights[group == k]) for k in (False, True))
    if np.any(np.sum(a.center * b.center, axis=1) > SPLIT_CEILING):
        return None
    for i, row in enumerate(turns):
        other = group == group[i]
        other[i] = False
        own = profile(turns[other], weights[other]).center
        rival = a.center if group[i] else b.center
        same = np.sum(row * own, axis=1)
        lead = same - np.sum(row * rival, axis=1)
        if np.any(same < (0.50, 0.36)) or np.any(lead < (0.12, 0.12)):
            return None
    return group


def _bounds(track):
    return sorted((c.start_ms, c.end_ms) for c in track.clips if c.end_ms > c.start_ms)


def _overlap(a, b):
    # Even one annotated overlap vetoes a late merge: abstain rather than undo a real duet.
    x, y = _bounds(a), _bounds(b)
    i = j = 0
    while i < len(x) and j < len(y):
        if min(x[i][1], y[j][1]) > max(x[i][0], y[j][0]):
            return True
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return False


def _observe(track, rate, nets):
    clips = track.clips
    eligible = sorted(
        (i for i, c in enumerate(clips) if c.end_ms - c.start_ms >= 1000),
        key=lambda i: clips[i].start_ms,
    )
    # Duplicate / touching annotations must not turn one utterance into many independent votes.
    keep = []
    for i in eligible:
        if keep and clips[i].start_ms - clips[keep[-1]].end_ms < 80:
            continue
        keep.append(i)
    if len(keep) > _MAX_TURNS:
        keep = [keep[i] for i in np.linspace(0, len(keep) - 1, _MAX_TURNS, dtype=int)]
    rows = []
    indices = []
    weights = []
    for i in keep:
        c = clips[i]
        lo = max(0, round(c.start_ms * rate / 1000))
        hi = min(len(track.audio), round(c.end_ms * rate / 1000))
        start = lo + max(0, hi - lo - 5 * rate) // 2
        y = track.audio[start : min(hi, start + 5 * rate)]
        if len(y) < rate or np.mean(y * y) < 1e-6:
            continue
        y = normalize_level(y)
        try:
            v = model_vectors(nets, y, rate)
        except (BvrError, ValueError, RuntimeError, OSError):
            continue
        if not np.isfinite(v).all() or np.any(np.linalg.norm(v, axis=-1) < 1e-5):
            continue
        indices.append(i)
        rows.append(v)
        weights.append(min(3.0, len(y) / rate))
    if not rows:
        return None
    w = np.asarray(weights)
    return profile(np.stack(rows), w), indices, w


def _eligible(t):
    return (
        t.kind == TrackKind.SPEECH
        and t.render_mode == RenderMode.SEPARATED_STEM
        and t.identity_review_eligible
        and not t.speaker_id
    )


def review_tracks(
    tracks: list[_RenderedTrack], rate: int, nets: Sequence[Callable], max_speakers: int
) -> tuple[list[_RenderedTrack], list[dict]]:
    """Never delete samples. One disjoint matching pass: no transitive A–B–C chaining."""
    obs = {
        i: o
        for i, t in enumerate(tracks)
        if _eligible(t) and (o := _observe(t, rate, nets)) is not None
    }
    decisions = []
    removed = set()
    changed = {}
    added = []
    counts = sum(t.kind == TrackKind.SPEECH for t in tracks)
    centers = {i: o[0].center for i, o in obs.items()}
    neighbors = {
        i: sorted(
            (
                (float(np.mean(np.sum(c * d, axis=1))), j)
                for j, d in centers.items()
                if j != i
            ),
            reverse=True,
        )
        for i, c in centers.items()
    }
    # A strong alternative (including a short, ineligible-to-merge rival) blocks the pair.
    for i, j in combinations(obs, 2):
        a, b = tracks[i], tracks[j]
        pa, pb = obs[i][0], obs[j][0]
        if min(len(pa.turns), len(pb.turns)) < _MIN_TURNS or _overlap(a, b):
            continue
        if not all(
            ns[0][1] == target and (len(ns) == 1 or ns[0][0] - ns[1][0] >= 0.045)
            for ns, target in ((neighbors[i], j), (neighbors[j], i))
        ):
            continue
        evidence = pair_evidence(pa, pb)
        if not passes_pair(evidence):
            continue
        # Do not absorb an independently supported second identity to save one track.
        if any(split_labels(o[0].turns, o[2]) is not None for o in (obs[i], obs[j])):
            continue
        changed[i] = replace(
            a,
            audio=np.add(a.audio, b.audio),
            clips=tuple(sorted((*a.clips, *b.clips), key=lambda c: c.start_ms)),
            models=tuple(dict.fromkeys((*a.models, *b.models, *_MODELS))),
            notes=(*a.notes, "identity_review:merged=" + b.track_id),
            confidence=min(a.confidence, b.confidence),
        )
        removed.add(j)
        counts -= 1
        decisions.append(
            {
                "action": "merge",
                "inputs": [a.track_id, b.track_id],
                "output": a.track_id,
                "cosine": evidence[0].round(4).tolist(),
                "min_support_fraction": round(evidence[2], 4),
            }
        )
    used = {t.track_id for t in tracks}
    for i, (p, ids, w) in obs.items():
        t = tracks[i]
        if (
            i in changed
            or i in removed
            or counts >= max_speakers
            or len(ids) != len(t.clips)
        ):
            continue
        bounds = _bounds(t)
        if any(f[1] > g[0] for f, g in pairwise(bounds)):
            continue
        labels = split_labels(p.turns, w)
        if labels is None:
            continue
        # An existing rival might already own these turns. Abstain instead of creating a duplicate identity.
        if any(
            passes_pair(
                pair_evidence(profile(p.turns[labels == k], w[labels == k]), o[0])
            )
            for k in (False, True)
            for j, o in obs.items()
            if j != i
        ):
            continue
        child = t.track_id + ".split_2"
        suffix = 2
        while child in used:
            suffix += 1
            child = f"{t.track_id}.split_{suffix}"
        used.add(child)
        move = {ids[q] for q in np.flatnonzero(labels)}
        sibling = np.zeros_like(t.audio)
        parent = t.audio.copy()
        for k in move:
            c = t.clips[k]
            sl = slice(
                max(0, round(c.start_ms * rate / 1000)),
                max(0, round(c.end_ms * rate / 1000)),
            )
            sibling[sl] = parent[sl]
            parent[sl] = 0
        for is_new, audio in ((False, parent), (True, sibling)):
            part = replace(
                t,
                track_id=child if is_new else t.track_id,
                label=t.label + " (split)" if is_new else t.label,
                audio=audio,
                clips=tuple(c for k, c in enumerate(t.clips) if (k in move) == is_new),
                notes=(*t.notes, "identity_review:split_from=" + t.track_id),
                models=tuple(dict.fromkeys((*t.models, *_MODELS))),
            )
            if is_new:
                added.append(part)
            else:
                changed[i] = part
        counts += 1
        decisions.append(
            {
                "action": "split",
                "input": t.track_id,
                "outputs": [t.track_id, child],
                "turns": [int((~labels).sum()), int(labels.sum())],
            }
        )
    return [
        *(changed.get(i, t) for i, t in enumerate(tracks) if i not in removed),
        *added,
    ], decisions
