"""Recover recurrent voices that diarization assigned to one extracted track."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import groupby, pairwise

import numpy as np

from ..audio import normalize_level, rms_dbfs
from ..config import EngineConfig
from ..embedding import l2_normalize
from ..errors import BvrError
from ..speaker_clustering import cluster_speaker_embeddings
from .config import DecompositionConfig
from .types import _SpeechCandidate


@dataclass(frozen=True)
class _Excerpt:
    clip: int
    start: int
    end: int
    vector: np.ndarray | None


def _supported_centers(
    excerpts: list[_Excerpt],
    min_samples: int,
    rivals: Sequence[np.ndarray],
    match: float,
    margin: float,
) -> np.ndarray | None:
    anchors = [
        e for e in excerpts if e.vector is not None and e.end - e.start >= min_samples
    ]
    if len(anchors) < 4 or len({e.clip for e in anchors}) < 2:
        return None
    # Bound the pairwise distance matrix on long recordings. Other excerpts
    # are still assigned to the accepted centers at rendering time.
    if len(anchors) > 96:
        anchors = [anchors[i] for i in np.linspace(0, len(anchors) - 1, 96, dtype=int)]
    matrix = np.stack([e.vector for e in anchors if e.vector is not None])
    weights = np.array([e.end - e.start for e in anchors])
    result = cluster_speaker_embeddings(
        matrix, weights=weights, max_speakers=2, min_silhouette=0.25
    )
    if result.num_speakers != 2:
        return None
    centers = np.stack(result.centroids)
    labels = np.asarray(result.labels)
    clip_ids = np.array([e.clip for e in anchors])
    for label in (0, 1):
        own = labels == label
        confirmed = 0
        confirmed_clips = 0
        competing = np.stack([centers[1 - label], *rivals])
        for clip in np.unique(clip_ids[own]):
            # A long turn can supply many nearly identical windows. Require
            # the identity to match a center built from *other* turns.
            other = own & (clip_ids != clip)
            if not np.any(other):
                return None
            mean = np.average(matrix[other], axis=0, weights=weights[other])
            if float(np.linalg.norm(mean)) <= 1e-12:
                return None
            center = l2_normalize(mean)
            test = own & (clip_ids == clip)
            score = matrix[test] @ center
            lead = score - np.max(matrix[test] @ competing.T, axis=1)
            support = int(weights[test][(score >= match) & (lead >= margin)].sum())
            confirmed += support
            confirmed_clips += int(support > 0)
        if confirmed_clips < 2 or confirmed < (2 / 3) * weights[own].sum():
            return None
    return centers


def _change_sample(
    audio: np.ndarray,
    left: _Excerpt,
    right: _Excerpt,
    direction: np.ndarray,
    embed: Callable[[np.ndarray], np.ndarray | None],
    rate: int,
) -> int:
    """Place a change inside adjacent windows using the two identified voices."""
    edge = right.start
    lo, hi = (left.start + edge) // 2, (edge + right.end) // 2
    context = round(0.75 * rate)
    best, boundary = -np.inf, edge
    for cut in np.linspace(lo, hi, 9, dtype=int):
        before = embed(audio[max(left.start, cut - context) : cut])
        after = embed(audio[cut : min(right.end, cut + context)])
        if before is not None and after is not None:
            score = float((before - after) @ direction)
            if score > best:
                best, boundary = score, int(cut)
    # Cut at a quiet waveform crossing to avoid a click on either stem.
    radius = round(0.03 * rate)
    start, end = max(lo, boundary - radius), min(hi, boundary + radius)
    level = np.abs(audio[start - 1 : end])
    return (
        start + int(np.argmin(np.maximum(level[:-1], level[1:])))
        if end > start
        else boundary
    )


def split_recurrent_voices(
    candidate: _SpeechCandidate,
    rivals: Sequence[np.ndarray],
    embed_voice: Callable[[np.ndarray, int], np.ndarray],
    engine: EngineConfig,
    config: DecompositionConfig,
) -> list[_SpeechCandidate]:
    """Partition the existing waveform only when both voices recur independently."""
    rate = engine.sample_rate
    analysis_window = max(1, round(engine.embedding_window_seconds * rate))

    def embed(audio: np.ndarray) -> np.ndarray | None:
        level = rms_dbfs(audio)
        if level is None or level < config.min_track_rms_dbfs:
            return None
        try:
            normalized = normalize_level(
                audio,
                target_rms_dbfs=engine.target_rms_dbfs,
                peak_ceiling_dbfs=engine.peak_ceiling_dbfs,
            )
            return embed_voice(normalized, rate)
        except (BvrError, OSError, RuntimeError, ValueError):
            return None

    excerpts: list[_Excerpt] = []
    for clip, (start, end, _) in enumerate(candidate.clips):
        first, last = round(start * rate), round(end * rate)
        count = max(1, round((last - first) / analysis_window))
        edges = np.linspace(first, last, count + 1).round().astype(int)
        for low, high in pairwise(edges):
            excerpts.append(
                _Excerpt(clip, int(low), int(high), embed(candidate.audio[low:high]))
            )
    centers = _supported_centers(
        excerpts,
        round(rate * max(0.5, config.min_solo_evidence_seconds)),
        rivals,
        engine.match_threshold,
        config.extraction_consistency_margin,
    )
    if centers is None:
        return [candidate]

    parent = int(np.argmax(centers @ candidate.embedding))
    mask = np.zeros(len(candidate.audio), dtype=bool)
    clips: list[list[tuple[float, float, float]]] = [[], []]
    for clip, rows in groupby(excerpts, key=lambda e: e.clip):
        parts = list(rows)
        labels = []
        for part in parts:
            label = parent
            if part.vector is not None:
                scores = centers @ part.vector
                extra = 1 - parent
                if (
                    scores[extra] >= config.extraction_consistency_threshold
                    and scores[extra] - scores[parent]
                    >= config.extraction_consistency_margin
                ):
                    label = extra
            labels.append(label)
        start = parts[0].start
        for i, part in enumerate(parts):
            label = labels[i]
            end = part.end
            if i + 1 < len(parts):
                if label == labels[i + 1]:
                    continue
                end = _change_sample(
                    candidate.audio,
                    part,
                    parts[i + 1],
                    centers[label] - centers[1 - label],
                    embed,
                    rate,
                )
            clips[label].append((start / rate, end / rate, candidate.clips[clip][2]))
            if label != parent:
                mask[start:end] = True
            start = end
    children = []
    for label in (parent, 1 - parent):
        duration = sum(end - start for start, end, _ in clips[label])
        if duration < config.min_speaker_track_seconds:
            return [candidate]
        children.append(
            replace(
                candidate,
                audio=np.where(
                    mask if label != parent else ~mask, candidate.audio, 0.0
                ),
                clips=tuple(clips[label]),
                embedding=centers[label],
                origins=(*candidate.origins, "recurrent_voice_split"),
                cluster_id=candidate.cluster_id if label == parent else None,
                cluster_similarity=None,
                competitor_similarity=None,
                # The gate ran on the parent before either child existed.
                crosstalk_gated_seconds=candidate.crosstalk_gated_seconds
                if label == parent
                else 0.0,
            )
        )
    return children
