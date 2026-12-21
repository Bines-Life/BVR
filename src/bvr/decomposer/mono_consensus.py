"""Retry unresolved single-channel speech only when independently verified sources explain it."""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np

from ..errors import BvrError
from .activity_edges import ORIGIN as EDGE_ORIGIN
from .activity_evidence import ORIGIN as ACTIVITY_ORIGIN
from .context import _DecomposerContext
from .contextual_dialogue import contextual_dialogue
from .crowded_dialogue import crowded_dialogue
from .direct_sources import source_proposals
from .four_dialogue import recover_four
from .fragment_groups import reassemble
from .fragment_remix import verified_fragment_remix, verified_fragment_triplet
from .guide_coverage import accounted_speech
from .independent_speech import ORIGIN
from .music_first_turns import _signal_residual_ratio
from .prompted_speech import ORIGIN as PROMPTED_ORIGIN
from .residual_triple import ORIGIN as RESIDUAL_ORIGIN
from .residual_windows import ORIGIN as PHRASE_ORIGIN
from .residual_windows import contains_two_voices
from .role_context import ORIGIN as CONTEXT_ORIGIN
from .subset_recovery import recover_subsets
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate
from .wideband_dialogue import verified_render, wideband_dialogue
from .wideband_merge import split_verified_pair


def recover_mono(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    normal = _recover_sources(engine, x, old, residual)
    guides, rem = normal if normal is not None else (old, residual)
    # A small residual can mean two true voices share an output. Only split
    # that guide after the ordinary recovery has finished and the other WAV
    # can be kept exactly as it was.
    if len(guides) == 2 and (
        normal is not None or np.linalg.norm(rem) < 0.30 * np.linalg.norm(x)
    ):
        try:
            split = split_verified_pair(engine, x, guides, rem)
            if split is not None:
                return split
        except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
            pass
    if normal is not None or not engine.config.refine_crowded_speech:
        return normal
    return recover_subsets(engine, x, old)


def _recover_sources(
    engine: _DecomposerContext,
    x: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    cfg = engine.config
    rate = engine.sample_rate
    if (
        engine._music_first_state is not None
        or cfg.num_speakers != -1
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or engine._blind_separator is None
        or engine._semantic is None
        or len(x) < 2 * rate
    ):
        return None
    norm = float(np.linalg.norm(x))
    old_ratio = float(np.linalg.norm(residual)) / max(1e-12, norm)
    usual_retry = old_ratio >= 0.30 and len(old) <= 3
    if norm < 1e-7:
        return None
    try:
        if (
            not usual_retry
            and len(old) < 3
            and not (
                len(old) == 2
                and cfg.max_speakers >= 3
                and contains_two_voices(engine, old)
            )
        ):
            return None
        minimum = max(2, len(old)) if usual_retry else 2
        views = None
        if consistent_role(engine, x, "speech"):
            for candidates, observations in source_proposals(
                engine, x, old, minimum, allow_fragments=len(old) >= 3
            ):
                if observations is not None:
                    views = observations
                if not candidates:
                    continue
                try:
                    accepted = _accept(
                        engine, x, old, candidates, old_ratio, usual_retry, norm
                    )
                except (
                    BvrError,
                    RuntimeError,
                    ValueError,
                    OSError,
                    np.linalg.LinAlgError,
                ):
                    continue
                if accepted is not None:
                    return accepted
                if views and len(candidates) == 2 and len(old) > 2:
                    joined = verified_fragment_remix(engine, x, old, views)
                    if joined is not None:
                        return joined
        if views and len(old) >= 4:
            triplet = verified_fragment_triplet(engine, x, old, views)
            if triplet is not None:
                return triplet
        if usual_retry:
            candidates = contextual_dialogue(engine, x, old, views)
            if candidates:
                accepted = _accept(
                    engine, x, old, candidates, old_ratio, usual_retry, norm
                )
                if accepted is not None:
                    return accepted
            candidates = wideband_dialogue(engine, x, old, views)
            if candidates:
                accepted = _accept(
                    engine, x, old, candidates, old_ratio, usual_retry, norm
                )
                if accepted is not None and verified_render(
                    engine, x, accepted[0], old
                ):
                    return accepted
        four = recover_four(engine, x, old)
        return four if four is not None else crowded_dialogue(engine, x, old)
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None


def _accept(engine, x, old, candidates, old_ratio, usual_retry, norm):
    rate = engine.sample_rate
    if len(candidates) < len(old):
        return reassemble(engine, x, old, candidates, old_ratio)
    recovered_triple = len(candidates) == 3 and any(
        RESIDUAL_ORIGIN in c.origins or PHRASE_ORIGIN in c.origins for c in candidates
    )
    if not usual_retry and not recovered_triple:
        return None
    empty = np.zeros_like(x)
    if not accounted_speech(old, candidates, empty, empty, rate):
        return None
    # Keep gallery IDs and a reliable existing slot order. An old mixed
    # guide is only an ordering preference, never a vote for source count.
    affinity = np.array(
        [[correlation(g.audio, c.audio) for c in candidates] for g in old]
    )
    orders = [
        indices
        for indices in permutations(range(len(candidates)), len(old))
        if all(
            g.speaker_id is None or g.speaker_id == candidates[i].speaker_id
            for g, i in zip(old, indices, strict=True)
        )
    ]
    if not orders:
        return None
    order = max(orders, key=lambda ids: sum(affinity[j, i] for j, i in enumerate(ids)))
    result = [
        candidates[i]
        for i in (*order, *(k for k in range(len(candidates)) if k not in order))
    ]
    # Keep a well-isolated old speaker byte-for-byte when the two estimates
    # agree on the isolated waveform. This matters when only a second
    # (or third) person was missing.
    if not recovered_triple:
        for j, i in enumerate(order):
            g, c = old[j], result[j]
            others = [
                abs(correlation(g.audio, o.audio))
                for k, o in enumerate(result)
                if k != j
            ]
            if (
                # Keep the actual waveforms that jointly passed the contextual check.
                CONTEXT_ORIGIN not in c.origins
                and EDGE_ORIGIN not in c.origins
                and affinity[j, i] > 0.955
                and max(others, default=0) < 0.13
                and _signal_residual_ratio(c.audio, g.audio) < 0.30
                and g.speaker_id == c.speaker_id
            ):
                result[j] = replace(
                    g,
                    origins=tuple(
                        dict.fromkeys((*g.origins, "retained_consensus_guide"))
                    ),
                )
    rem = x - sum((c.audio for c in result), start=np.zeros_like(x))
    ratio = float(np.linalg.norm(rem)) / norm
    if (
        ratio > 0.25
        or ratio
        > (min(0.18, old_ratio + 0.025) if recovered_triple else 0.62 * old_ratio)
        or not any(
            any(
                o in c.origins
                for o in (
                    ORIGIN,
                    PROMPTED_ORIGIN,
                    ACTIVITY_ORIGIN,
                    RESIDUAL_ORIGIN,
                    PHRASE_ORIGIN,
                )
            )
            for c in result
        )
    ):
        return None
    return result, rem
