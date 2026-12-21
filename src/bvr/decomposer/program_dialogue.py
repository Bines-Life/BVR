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
from .guide_coverage import accounted_speech
from .music_first_activity import _fit_music_stems
from .music_first_turns import _signal_residual_ratio
from .program_guides import preserves_guides, uncertain_song_intervals
from .program_positions import program_positions
from .program_windows import guided_dialogue, independent_dialogue
from .solo_position import solo_positions
from .sung_evidence import consistent_role, correlation, scores, sung_confidence
from .types import _SpeechCandidate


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
    pos = program_positions(mix, side, rate) or solo_positions(mix, side, rate)
    if pos is None:
        return None
    a, b = pos
    one = (side - b * mix) / (a - b)
    two = mix - one
    try:
        for dialogue, song in ((one, two), (two, one)):
            if not consistent_role(engine, dialogue, "speech") or not consistent_role(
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
                candidates = independent_dialogue(engine, dialogue)
            if candidates is None:
                continue
            if not accounted_speech(
                (g for g in guides if g.speaker_id is not None),
                candidates,
                vocals,
                music,
                rate,
            ):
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
            unclassified: tuple[tuple[float, float], ...] = ()
            if not recognized:
                selection = uncertain_song_intervals(
                    state, guides, candidates, dialogue, vocals, music, intervals, rate
                )
                if selection is None:
                    continue
                intervals, unclassified = selection
            sung = _fade_regions(vocals, rate, intervals, fade_ms=cfg.fade_ms)
            engine._music_first_state = replace(
                state,
                route="stereo_dialogue_over_song"
                if recognized
                else "stereo_dialogue_over_music",
                vocals_scaled=vocals,
                accompaniment_scaled=music,
                vocal_music_intervals=intervals,
                vocal_music_confidence=state.vocal_music_confidence
                if intervals and not recognized
                else min(evidence),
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
