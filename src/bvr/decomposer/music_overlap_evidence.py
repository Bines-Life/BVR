"""Test a local alternative to the assumption that music-backed speech is taking turns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._soundscape_taxonomy import family_scores
from ..audio import normalize_level
from ..errors import BvrError
from .context import _DecomposerContext
from .music_image_filter import filter_music_images
from .stereo_recovery import _restore_turn_edges
from .stereo_validation import _distinct_voices, _simultaneous, _speech_excerpts
from .types import _SpeechCandidate

MUSIC_PAIR_ORIGIN = "sepformer:verified_music_overlap"


@dataclass
class MusicPair:
    speakers: list[_SpeechCandidate]
    accompaniment: np.ndarray
    spatial: bool


def verified_music_pair(
    engine: _DecomposerContext,
    mix: np.ndarray,
    side: np.ndarray | None,
    vocals: np.ndarray,
    bed: np.ndarray,
) -> MusicPair | None:
    sep, semantic = engine._blind_separator, engine._semantic
    if sep is None or semantic is None:
        return None
    rate = engine.sample_rate
    if np.linalg.norm(bed) < 0.03 * np.linalg.norm(mix):
        return None
    try:
        raw = sep.separate(mix)
        if len(raw) != 3 or any(len(s) != len(mix) for s in raw):
            return None
        matrix = np.column_stack(raw).astype(np.float64)
        gains, _, rank, _ = np.linalg.lstsq(matrix, mix, rcond=None)
        if rank != 3 or not np.all(np.isfinite(gains)):
            return None
        images = (matrix * gains).T.astype(np.float32)
        norms = np.linalg.norm(images, axis=1)
        if np.min(norms) < 0.025 * np.linalg.norm(mix):
            return None
        affinity = (images @ bed) / (norms * max(np.linalg.norm(bed), 1e-12))
        order = np.argsort(affinity)
        music = int(order[-1])
        voices = list(order[:-1])
        if affinity[music] < 0.50 or affinity[music] - affinity[order[-2]] < 0.20:
            return None
        scores = family_scores(
            semantic.probabilities(normalize_level(images[music]), rate)
        )
        if (
            scores["singing"] >= engine.config.event_threshold
            or scores["speech"] >= 0.45
            or scores["music"]
            < max(engine.config.event_threshold, scores["speech"] + 0.10)
        ):
            return None
        if (
            np.min(
                (images[voices] @ vocals)
                / (norms[voices] * max(np.linalg.norm(vocals), 1e-12))
            )
            < 0.18
        ):
            return None
        filtered, spatial = filter_music_images(
            mix, side, images[[*voices, music]], vocals, bed, rate
        )
        candidates = []
        anchors = []
        for index, audio in zip(voices, filtered[:2], strict=True):
            # Require the raw blind outputs themselves to contain the two voices;
            # the channel filter must not manufacture evidence of a second speaker.
            c = engine._analyze_candidate(images[index], MUSIC_PAIR_ORIGIN)
            if c is None:
                return None
            v = _speech_excerpts(engine, c)
            if v is None:
                return None
            anchors.append(v)
            clean = engine._analyze_candidate(audio, MUSIC_PAIR_ORIGIN)
            if clean is None:
                return None
            clean = _restore_turn_edges(clean, audio, rate, engine.config.fade_ms)
            own = v.mean(axis=0)
            corr = float(clean.embedding @ own / max(1e-12, np.linalg.norm(own)))
            if corr < engine._engine_config.match_threshold:
                return None
            candidates.append(clean)
        if not _distinct_voices(
            anchors[0],
            anchors[1],
            engine._engine_config.match_threshold,
            engine.config.extraction_consistency_margin,
        ):
            return None
        if not _simultaneous(candidates[0].audio, candidates[1].audio, rate):
            return None
        engine._assign_known_identities(candidates)
        if (
            candidates[0].speaker_id
            and candidates[0].speaker_id == candidates[1].speaker_id
        ):
            return None
        return MusicPair(candidates, filtered[2], spatial)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
