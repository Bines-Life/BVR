"""Re-extract dialogue from a verified stereo speech bus over a separate song."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .audio_ops import _fade_regions, _frame_activity_intervals
from .constants import _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR
from .context import _DecomposerContext
from .music_first_activity import _fit_music_stems
from .music_first_turns import _signal_residual_ratio
from .program_guides import all_guides_retained, preserves_guides
from .program_positions import program_positions
from .program_windows import guided_dialogue
from .sung_evidence import correlation, scores, sung_confidence
from .types import _SpeechCandidate


def _role(engine, x, role):
    # Independent time slices must agree about these spatial images throughout
    # the program. Do not treat background music next to a real talker as a song bus.
    rate = engine.sample_rate
    active = False
    floor = 0.015 * float(np.mean(x * x))
    for chunk in np.array_split(x, max(2, round(len(x) / (2.5 * rate)))):
        if np.mean(chunk * chunk) < floor:
            continue
        s = scores(engine, chunk)
        if role == "speech":
            if s["speech"] < 0.68 or max(s["music"], s["singing"]) > s["speech"] - 0.18:
                return False
        elif s["speech"] > 0.28 or s["music"] < 0.38:
            return False
        active = True
    return active


def separate_program_dialogue(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    guides: list[_SpeechCandidate],
):
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    if (
        state is None
        or master.channels != 2
        or engine._music is None
        or engine._semantic is None
        or engine._blind_separator is None
        or not guides
        or cfg.num_speakers != -1
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or state.verified_overlap_intervals
    ):
        return None
    side = (
        remove_dc(
            _resample(
                (master.samples[:, 0] - master.samples[:, 1]) * 0.5,
                master.sample_rate,
                rate,
            )
        )
        * gain
    )
    pos = program_positions(mix, side, rate)
    if pos is None:
        return None
    a, b = pos
    one = (side - b * mix) / (a - b)
    two = mix - one
    try:
        for dialogue, song in ((one, two), (two, one)):
            if not _role(engine, dialogue, "speech") or not _role(
                engine, song, "music"
            ):
                continue
            fitted = _fit_music_stems(song, *engine._music.separate(song, rate))
            if fitted is None or fitted[2] > _MUSIC_FIRST_MAX_RECONSTRUCTION_ERROR:
                continue
            vocals, music, _ = fitted
            # Verify the vocal stem separately: the whole song often gets only
            # a generic music tag even when there are clearly audible lyrics.
            song_parts = np.array_split(vocals, max(1, round(len(mix) / (5 * rate))))
            evidence = [sung_confidence(engine, p) for p in song_parts]
            recognized = all(evidence)
            if abs(correlation(vocals, dialogue)) > 0.18:
                continue
            if scores(engine, music)["music"] < 0.45:
                continue
            candidates = guided_dialogue(engine, dialogue, guides)
            if candidates is None:
                continue
            if {g.speaker_id for g in guides if g.speaker_id} - {
                c.speaker_id for c in candidates
            }:
                continue
            # No confidently spoken guide may disappear from the proposal. Check
            # each old clip locally; waveform projection can explain mixed guides.
            if not preserves_guides(engine, guides, candidates, vocals, music):
                continue
            speech = sum((c.audio for c in candidates), start=np.zeros_like(mix))
            ratio = _signal_residual_ratio(dialogue, speech)
            if ratio > 0.30:
                continue
            intervals = tuple(
                _frame_activity_intervals(
                    vocals, rate, relative_floor_db=38, absolute_floor_dbfs=-57
                )
            )
            if not intervals:
                continue
            if not recognized:
                # Uncertain singing is not evidence for removing a speaker. We
                # can still improve already attributed speech if *every* old
                # speaker independently maps to a different waveform, no known
                # singing would be lost, and the old voices miss substantial
                # energy from the physically separated dialogue channel.
                old = sum((g.audio for g in guides), start=np.zeros_like(mix))
                if (
                    state.vocal_music_intervals
                    or _signal_residual_ratio(dialogue, old) < 0.30
                    or not all_guides_retained(guides, candidates, vocals, rate)
                ):
                    continue
                unclassified = intervals
                intervals = ()
            else:
                unclassified = ()
            sung = _fade_regions(vocals, rate, intervals, fade_ms=cfg.fade_ms)
            engine._music_first_state = replace(
                state,
                route="stereo_dialogue_over_song"
                if recognized
                else "stereo_dialogue_over_music",
                vocals_scaled=vocals,
                accompaniment_scaled=music,
                vocal_music_intervals=intervals,
                vocal_music_confidence=min(evidence),
                music_intervals=((0, len(mix) / rate),),
                speech_intervals=tuple(
                    merge_intervals((s, e) for c in candidates for s, e, _ in c.clips)
                ),
                speech_turns=sum(len(c.clips) for c in candidates),
                unclassified_intervals=unclassified,
                unresolved_overlap=False,
                overlap_residual_ratio=ratio,
                conservative_embedding_fallbacks=0,
                background_models=("audio-tagger", "spleeter", "sepformer-libri3mix"),
            )
            return candidates, mix - speech - sung, []
    except (BvrError, RuntimeError, OSError, ValueError, np.linalg.LinAlgError):
        return None
    return None
