"""Resolve local disagreements between spoken turns, sung vocals and music residual."""

from dataclasses import replace

import numpy as np

from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .cinematic_singer import recover_cinematic_singer
from .constants import _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
from .context import _DecomposerContext
from .music_first_turns import _signal_residual_ratio
from .soundtrack_completion import complete_owned_turn
from .soundtrack_discovery import find_missed_song
from .soundtrack_faint import restore_faint_turns
from .soundtrack_gaps import recover_background_turns
from .soundtrack_partial import complete_partial_turns
from .soundtrack_provenance import transfer_models
from .soundtrack_residual import calibrated, unsupported_turn
from .soundtrack_returned_copy import restore_residual_copy
from .soundtrack_roles import correct_roles
from .soundtrack_sung_component import remove_sung_components
from .soundtrack_tail import return_sung_tails
from .soundtrack_words import recover_returning_words
from .types import _SpeechCandidate


def repair_soundtrack(
    engine: _DecomposerContext,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray]:
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    if (
        state is None
        or state.route not in ("turn_grouping", "overlap_separation")
        or cfg.num_speakers != -1
        or cfg.continuous_sepformer_stems
        or getattr(engine, "_gallery", None) is not None
        or not tracks
        or engine._semantic is None
        or engine._music is None
        or engine._extractor is None
    ):
        return tracks, residual
    try:
        # A short quiet response is not necessarily spurious. Check both its
        # semantics and VAD before returning an isolated non-speech turn to background.
        kept = [
            c
            for c in tracks
            if not (
                len(tracks) > 1
                and state.route == "turn_grouping"
                and unsupported_turn(engine, c)
            )
        ]
        if not kept:
            return tracks, residual
        retained = kept.copy()
        dropped = len(tracks) - len(kept)
        old_song = (
            state.singing_rendered
            if state.singing_rendered is not None
            else _fade_regions(
                state.vocals_scaled,
                rate,
                state.vocal_music_intervals,
                fade_ms=cfg.fade_ms,
            )
        )
        song = old_song.copy()
        edits = []
        sung = []
        tails = []
        faint = []
        words = []
        copies = []
        components = []
        song_confidence = state.vocal_music_confidence
        proj: list[tuple[float, float]] = []
        holes: list[tuple[float, float]] = []
        partial: list[tuple[float, float]] = []
        if state.vocal_music_intervals:
            kept, song, edits, sung = correct_roles(engine, state, mix, kept, song)
            keep, tails = return_sung_tails(engine, state, kept, song)
            if tails:
                kept = [kept[i] for i in keep]
                retained = [retained[i] for i in keep]
                dropped += len(tails)
                edits.extend(tails)
                sung.extend(tails)
        elif state.route == "overlap_separation":
            kept, song, edits, sung, song_confidence = find_missed_song(
                engine, state, mix, kept, song
            )
            keep = [
                i
                for i, t in enumerate(kept)
                if "soundtrack:only_singer" not in t.origins
            ]
            dropped += len(kept) - len(keep)
            retained = [retained[i] for i in keep]
            kept = [kept[i] for i in keep]
        if state.route == "overlap_separation" and state.unresolved_overlap:
            revised = (
                replace(
                    state,
                    vocal_music_intervals=tuple(
                        merge_intervals([*state.vocal_music_intervals, *sung])
                    ),
                )
                if sung
                else state
            )
            kept, holes, diar = recover_background_turns(engine, revised, kept, mix)
            # A large residual can be music or sound effects. Recalibrate
            # existing speakers only after verifying actual missing dialogue.
            if holes:
                kept, proj = calibrated(engine, revised, mix, kept)
                try:
                    kept, partial = complete_partial_turns(
                        engine, revised, mix, kept, diar, song
                    )
                except (BvrError, RuntimeError, ValueError, OSError):
                    pass  # The verified whole turns are still valid.
            try:
                kept, faint = restore_faint_turns(
                    engine, revised, mix, kept, diar, song
                )
            except (BvrError, RuntimeError, ValueError, OSError):
                pass
    except (BvrError, RuntimeError, ValueError, OSError):
        return tracks, residual
    # Final moves are equal and opposite between speaker and song. Compute any
    # earlier change to the background first, so it remains bit-identical.
    changed = bool(dropped or edits or proj or holes or faint)
    if changed:
        diff = old_song - song
        retained_ids = {id(c) for c in retained}
        for c in tracks:
            if id(c) not in retained_ids:
                diff += c.audio
        for old, new in zip(retained, kept, strict=True):
            if old.audio is not new.audio:
                diff += old.audio - new.audio
        background = residual + diff
    else:
        background = residual
    completed = []
    if faint and cfg.recover_dialogue_gaps:
        try:
            kept, background, completed = complete_owned_turn(
                engine,
                mix,
                kept,
                background,
                faint,
                diar[1],
                (*revised.vocal_music_intervals, *revised.unclassified_intervals),
            )
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    if state.vocal_music_intervals:
        try:
            kept, song, copies = restore_residual_copy(engine, state, mix, kept, song)
            edits.extend(copies)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
        try:
            kept, song, words = recover_returning_words(engine, state, mix, kept, song)
            edits.extend(words)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
        try:
            kept, song, components = remove_sung_components(engine, state, kept, song)
            edits.extend(components)
            sung.extend(components)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    cinematic = []
    if cfg.cinematic_vocals and not (state.vocal_music_intervals or sung):
        try:
            kept, background, song, cinematic, song_confidence = (
                recover_cinematic_singer(engine, state, mix, kept, background, song)
            )
            edits.extend(cinematic)
            sung.extend(cinematic)
        except (BvrError, RuntimeError, ValueError, OSError):
            pass
    if not (changed or copies or words or components or cinematic):
        return tracks, residual
    ratio = state.overlap_residual_ratio
    unresolved = state.unresolved_overlap
    if ratio is not None and state.speech_intervals:
        mask = _fade_regions(
            np.ones_like(mix), rate, state.speech_intervals, fade_ms=cfg.fade_ms
        )
        target = mask * (state.vocals_scaled - (song - old_song))
        total = sum((t.audio for t in kept), start=np.zeros_like(mix))
        ratio = _signal_residual_ratio(target, total * (mask > 0))
        unresolved = ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
    origins = {o for t in kept for o in t.origins}
    if tails:
        origins.add("soundtrack:paired_roles")
    role_models = ["audio-tagger", "spleeter", *transfer_models(origins, cfg)]
    engine._music_first_state = replace(
        state,
        background_models=(
            tuple(dict.fromkeys((*state.background_models, *role_models)))
            if cinematic or completed
            else state.background_models
        ),
        soundtrack_role_models=tuple(dict.fromkeys(role_models)) if edits else (),
        singing_rendered=song,
        vocal_music_confidence=song_confidence,
        vocal_music_intervals=tuple(
            merge_intervals([*state.vocal_music_intervals, *sung])
        ),
        soundtrack_turn_intervals=tuple(edits),
        soundtrack_projection_intervals=tuple(proj),
        soundtrack_background_turns=tuple(holes),
        soundtrack_partial_turns=tuple(partial),
        soundtrack_faint_turns=tuple(faint),
        soundtrack_completed_dialogue=tuple(completed),
        soundtrack_sung_tails=tuple(tails),
        soundtrack_singing_from_speech=tuple(
            merge_intervals([*components, *cinematic])
        ),
        soundtrack_singing_from_background=tuple(cinematic),
        soundtrack_returned_words=tuple(words),
        soundtrack_residual_copies=tuple(copies),
        overlap_residual_ratio=ratio,
        unresolved_overlap=unresolved,
        soundtrack_rejected_turns=dropped,
        accompaniment_reference_residual=residual
        if state.accompaniment_reference_residual is None
        else state.accompaniment_reference_residual,
    )
    return kept, background
