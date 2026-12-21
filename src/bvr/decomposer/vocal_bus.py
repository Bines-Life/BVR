"""Revisit a music-first turn only if its proposed voices survive removal of the bed."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..errors import BvrError
from .context import _DecomposerContext
from .echo_evidence import guide_order
from .fragment_evidence import single_voices
from .guide_coverage import accounted_speech
from .program_windows import checked_windows
from .residual_witness import explains_mixture
from .types import _SpeechCandidate
from .vocal_bus_evidence import (
    missing_activity,
    side_explained,
    weak_bed,
)
from .vocal_bus_guides import guide_combinations, verify_retained
from .vocal_bus_stereo import stereo_images
from .vocal_bus_window import ORIGIN, dialogue_window


def recover_vocal_dialogue(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    if (
        state is None
        or state.route not in ("turn_grouping", "overlap_separation")
        or cfg.num_speakers != -1
        or cfg.max_speakers < 2
        or not (1 <= len(old) <= 3)
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or engine._blind_separator is None
        or engine._diarizer is None
        or engine._semantic is None
        or state.vocal_music_intervals
        or state.unclassified_intervals
        or not state.speech_intervals
        or master.channels not in (1, 2)
        or len(mix) < 2 * rate
        or not weak_bed(mix, state.accompaniment_scaled, rate)
    ):
        return None
    try:
        dry = mix - state.accompaniment_scaled
        side = None
        if master.channels == 2:
            diff = 0.5 * (master.samples[:, 0] - master.samples[:, 1])
            if np.any(diff):
                side = gain * remove_dc(_resample(diff, master.sample_rate, rate))
                if len(side) != len(mix):
                    return None

        def checked(lo, hi):
            local = dialogue_window(engine, mix[lo:hi], dry[lo:hi])
            if not local or side is None:
                return local
            return stereo_images(engine, mix[lo:hi], dry[lo:hi], side[lo:hi], local)

        parts = checked_windows(engine, dry, checked)
        if (
            not parts
            or len(parts) < max(2, len(old))
            or not missing_activity(old, parts, rate)
        ):
            return None
        empty = np.zeros_like(mix)
        for candidate, retained in guide_combinations(old, parts, rate):
            signals = [c.audio for c in candidate]
            if not explains_mixture(dry, np.stack(signals), rate):
                continue
            known = [c.speaker_id for c in candidate if c.speaker_id]
            if len(known) != len(set(known)) or any(
                c.identity_ambiguous for c in candidate
            ):
                continue
            if not accounted_speech(old, candidate, empty, empty, rate):
                continue
            if side is not None and not side_explained(side, candidate, mix, rate):
                continue
            if retained and not verify_retained(engine, mix, dry, candidate):
                continue
            if single_voices(engine, signals):
                parts = candidate
                break
        else:
            return None
        parts = guide_order(old, parts)
        parts = [
            replace(c, origins=tuple(dict.fromkeys((*c.origins, ORIGIN))))
            for c in parts
        ]
        total = sum(signals, start=empty)
        dry_norm = float(np.linalg.norm(dry))
        ratio = float(np.linalg.norm(dry - total)) / max(1e-12, dry_norm)
        engine._music_first_state = replace(
            state,
            route="verified_vocal_dialogue",
            overlap_residual_ratio=ratio,
            unresolved_overlap=False,
            background_models=tuple(
                dict.fromkeys((*state.background_models, "sepformer-libri3mix"))
            ),
        )
        return parts, residual + sum((c.audio for c in old), start=empty) - total
    except (BvrError, RuntimeError, OSError, ValueError, np.linalg.LinAlgError):
        return None
