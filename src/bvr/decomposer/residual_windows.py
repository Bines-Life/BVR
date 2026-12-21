"""Use the same source checks on local excerpts when a longer recording remains mixed."""

from __future__ import annotations

from math import ceil

import numpy as np

from ..audio import normalize_level
from ..errors import BvrError
from .activity_evidence import confirms_activity
from .fragment_evidence import single_voices
from .guide_coverage import accounted_speech
from .phrase_assignment import join_phrases, phrase_blocks, phrase_order
from .phrase_fusion import refine_phrase
from .residual_witness import explains_mixture
from .shift_consensus import one_dominant_stream
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role

ORIGIN = "sepformer:verified_speech_phrases"


def contains_two_voices(engine, tracks) -> bool:
    """Positive evidence of two recurring slots on one output in the same window."""
    diarizer = engine._diarizer
    if not tracks or diarizer is None:
        return False
    rate, n = engine.sample_rate, len(tracks[0].audio)
    width = min(8 * rate, n)
    for lo in np.linspace(0, n - width, 1 + ceil((n - width) / (6 * rate))).astype(int):
        xs = [normalize_level(c.audio[lo : lo + width]) for c in tracks]
        both = np.ones(len(xs), dtype=bool)
        for offset in (0, round(0.8 * rate)):
            data = diarizer.local_activity(xs, offset)
            if data is None:
                return False
            labels, _, hop = data
            times = np.sort(labels.sum(axis=1) * hop, axis=1)
            if times.shape[1] < 2:
                return False
            both &= times[:, -2] >= np.maximum(0.32, 0.12 * times[:, -1])
            if not both.any():
                break
        if both.any():
            return True
    return False


def retry_phrases(engine, x, guides, initial, separate_short):
    if (
        len(guides) > 2
        or len(initial or []) >= 3
        or engine.config.max_speakers < 3
        or engine.config.num_speakers != -1
        or engine._diarizer is None
    ):
        return None
    try:
        blocks = phrase_blocks(x, engine.sample_rate)
        if not blocks:
            return None
        if initial and len(initial) == 2:
            rem = x - initial[0].audio - initial[1].audio
            if np.linalg.norm(rem) < 0.20 * np.linalg.norm(
                x
            ) and not contains_two_voices(engine, initial):
                return None
        groups = []
        old_per_phrase = []
        for lo, hi in blocks:
            z = x[lo:hi]
            local, _, _ = engine._extract_conventional_speech_tracks(z)
            for parts, views in separate_short(engine, z, local, 2):
                if not parts and views and one_dominant_stream(views, z):
                    c = engine._analyze_candidate(z, ORIGIN)
                    if c is not None:
                        parts = [
                            _restore_turn_edges(
                                c, z, engine.sample_rate, engine.config.fade_ms
                            )
                        ]
                        engine._assign_known_identities(parts)
                if parts and _explains_block(engine, z, local, parts):
                    groups.append(parts)
                    old_per_phrase.append(local)
                    break
            else:
                return None
        reference = next((g for g in groups if len(g) == 3), None)
        if reference is None:
            return None
        found = join_phrases(engine, x, blocks, groups, ORIGIN, reference)
        if not found:
            return None
        disputed = {
            i for i, c in enumerate(found) if not single_voices(engine, [c.audio])
        }
        if not disputed:
            return found
        # Short clean-sounding estimates may expose a second talker in longer
        # context. Re-estimate only those tracks and verify the actual hybrid.
        revised = []
        changed = False
        for (lo, hi), parts, local in zip(blocks, groups, old_per_phrase, strict=True):
            order = phrase_order(engine, parts, reference)
            if order is None:
                return None
            affected = {i for i, k in enumerate(order) if k in disputed}
            newer = refine_phrase(engine, x[lo:hi], parts, affected)
            if newer is not None:
                if phrase_order(
                    engine, newer, reference
                ) != order or not _explains_block(engine, x[lo:hi], local, newer):
                    return None
                parts = newer
                changed = True
            revised.append(parts)
        if changed:
            found = join_phrases(engine, x, blocks, revised, ORIGIN, reference)
            if found and single_voices(engine, [c.audio for c in found]):
                return found
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        pass
    return None


def _explains_block(engine, z, local, parts):
    signals = [c.audio for c in parts]
    empty = np.zeros_like(z)
    return (
        not any(c.identity_ambiguous for c in parts)
        and explains_mixture(z, np.stack(signals), engine.sample_rate)
        and all(consistent_role(engine, s, "speech") for s in signals)
        and accounted_speech(local, parts, empty, empty, engine.sample_rate)
        and (
            confirms_activity(engine, z, signals, parts)
            if len(parts) > 1
            else single_voices(engine, signals)
        )
    )
