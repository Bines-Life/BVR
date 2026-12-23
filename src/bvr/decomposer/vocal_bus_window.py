"""Verify each speaker with and without the fitted accompaniment."""

from __future__ import annotations

import numpy as np

from .activity_evidence import activity_window, confirms_activity
from .context import _DecomposerContext
from .fragment_evidence import single_voices
from .shift_consensus import one_dominant_stream, separation_views, stable_groups
from .speech_projection import project_speech
from .stereo_recovery import _restore_turn_edges
from .sung_evidence import consistent_role, sung_confidence
from .types import _SpeechCandidate
from .vocal_bus_evidence import matches_observation, quiet_mask, speaker_order

ORIGIN = "spleeter:verified_vocal_dialogue"


def dialogue_window(
    engine: _DecomposerContext, mix: np.ndarray, dry: np.ndarray
) -> list[_SpeechCandidate] | None:
    rate = engine.sample_rate
    if not consistent_role(engine, dry, "speech"):
        return None
    dv = separation_views(engine, dry)
    parts = activity_window(engine, dry, dv, 2)
    if not parts and not one_dominant_stream(dv, dry):
        return _from_mix(engine, mix, dry, dv)
    raw = separation_views(engine, mix)
    if parts:
        if any(c.identity_ambiguous for c in parts):
            return None
        if not matches_observation(mix, parts, raw, rate):
            return None
        signals = [c.audio for c in parts]
        return parts if confirms_activity(engine, mix, signals, parts) else None
    if not one_dominant_stream(raw, mix) or not single_voices(engine, [dry]):
        return None
    c = engine._analyze_candidate(dry, ORIGIN)
    if c is None:
        return None
    only = [_restore_turn_edges(c, dry, rate, engine.config.fade_ms)]
    engine._assign_known_identities(only)
    return None if only[0].identity_ambiguous else only


def _from_mix(
    engine: _DecomposerContext,
    mix: np.ndarray,
    dry: np.ndarray,
    dry_views: list[np.ndarray],
) -> list[_SpeechCandidate] | None:
    # The weak-bed subtraction can change the speech tag on a quiet edge.
    # Require a separate, fully verified speaker group on the original mix.
    rate = engine.sample_rate
    groups = {
        n: stable_groups(dry_views, dry, n, rate)
        for n in range(2, min(3, engine.config.max_speakers) + 1)
    }
    if not any(groups.values()):
        return None
    observed = activity_window(engine, mix, separation_views(engine, mix), 2)
    if not observed or any(c.identity_ambiguous for c in observed):
        return None
    raw = np.stack([c.audio for c in observed])
    for group in groups.get(len(observed), []):
        sources = project_speech(dry, list(group), rate)
        order = speaker_order(raw, np.stack(sources), rate)
        if order is None:
            continue
        parts = []
        for z in sources:
            c = engine._analyze_candidate(z, "sepformer:mix_activity_checked")
            if c is None or sung_confidence(engine, z):
                break
            c = _restore_turn_edges(c, z, rate, engine.config.fade_ms)
            if not consistent_role(engine, c.audio, "speech") or not (
                quiet_mask(z, c.audio, rate) or consistent_role(engine, z, "speech")
            ):
                break
            parts.append(c)
        if len(parts) != len(observed):
            continue
        signals = [c.audio for c in parts]
        if speaker_order(raw, np.stack(signals), rate) != order:
            continue
        if not all(confirms_activity(engine, z, signals, parts) for z in (dry, mix)):
            continue
        engine._assign_known_identities(parts)
        if all(
            not parts[j].identity_ambiguous and parts[j].speaker_id == c.speaker_id
            for c, j in zip(observed, order, strict=True)
        ):
            return parts
    return None
