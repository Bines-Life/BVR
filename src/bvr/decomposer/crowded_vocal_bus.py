"""Check variable-count proposals on dialogue left after removing the fitted bed."""

from dataclasses import replace
from itertools import combinations

import numpy as np

from ..audio import MasterAudio
from ..errors import BvrError
from ..separation.variable_count import MODEL_ID
from .context import _DecomposerContext
from .duplicate_proposal import combine_duplicate
from .recursive_four import aligned_subset
from .residual_windows import contains_two_voices
from .speech_projection import project_speech
from .subset_activity import observed_overlaps
from .subset_recovery import ORIGIN as SUBSET_ORIGIN
from .subset_recovery import _consider
from .sung_evidence import consistent_role
from .types import _SpeechCandidate
from .vocal_bus_evidence import _power, weak_bed

ROUTE = "verified_crowded_dialogue"


def _quiet_accompaniment(mix, bed, rate):
    if bed.shape != mix.shape or not len(mix):
        return False
    p, q = _power(mix, rate), _power(bed, rate)
    return bool(
        p.sum() > 1e-9
        and q.sum() <= 0.08**2 * p.sum()
        and np.all(q <= 0.30**2 * np.maximum(p, 0.20 * p.mean()))
    )


def _retains_accompaniment(
    bed: np.ndarray, remainder: np.ndarray, mix: np.ndarray, rate: int
) -> bool:
    # A good dialogue sum alone can swallow a quiet bed and still pass the mixture
    # tolerance. Look for its waveform in the actual additive background locally.
    floor = 1e-6 * float(mix @ mix)
    blocks = max(1, round(len(mix) / (0.5 * rate)))
    for b, r in zip(
        np.array_split(bed, blocks), np.array_split(remainder, blocks), strict=True
    ):
        power = float(b @ b)
        if power > floor and abs(float(r @ b) - power) > 0.5 * power:
            return False
    return True


def _repairs(dry, seeds, pair):
    yield seeds
    for group in combinations(range(len(seeds)), 2):
        ids = list(group)
        corrected = aligned_subset(dry, seeds, ids, pair.separate, np.asarray, 0.80)
        if corrected is not None:
            repaired = seeds.copy()
            repaired[ids] = corrected
            yield repaired


def recover_crowded_bus(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
    *,
    decoded: np.ndarray,
    gain: float,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    cfg, state, rate = engine.config, engine._music_first_state, engine.sample_rate
    if (
        not cfg.refine_crowded_speech
        or cfg.num_speakers != -1
        or state is None
        or state.route != "turn_grouping"
        or not state.speech_intervals
        or state.vocal_music_intervals
        or state.unclassified_intervals
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.max_speakers < 4
        or not 1 <= len(old) < min(5, cfg.max_speakers)
        or engine._gallery is not None
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or not 2 * rate <= len(mix) <= 8 * rate
        or rate != 16000
        or not (
            master.channels == 1
            or (
                master.channels == 2
                and np.array_equal(master.samples[:, 0], master.samples[:, 1])
            )
        )
        or engine._variable_count is None
        or not engine._variable_count.available
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
        or not _quiet_accompaniment(mix, state.accompaniment_scaled, rate)
    ):
        return None
    dry = mix - state.accompaniment_scaled
    try:
        if not contains_two_voices(engine, old) or not all(
            consistent_role(engine, a, "speech") and observed_overlaps(engine, a)
            for a in (mix, dry)
        ):
            return None
        # Avoid carving speech harmonics out of the input to the narrow-band model
        # when even the loudest local bed is weak. Always verify/edit against dry.
        use_original = weak_bed(mix, state.accompaniment_scaled, rate)
        source = decoded if use_original else dry
        raw = engine._variable_count.separate(source)
        minimum = max(4, len(old) + 1)
        if raw is None or not minimum <= len(raw) <= 5:
            return None
        seeds = np.stack(project_speech(source, list(raw), rate))
        if use_original:
            # The public model expects original PCM and normalizes it internally.
            # Convert its aligned outputs to the units of BVR's fitted bed.
            seeds = np.stack(project_speech(dry, list(seeds * gain), rate))
        groups = [seeds]
        reduced = combine_duplicate(engine, dry, seeds) if minimum <= 4 else None
        if reduced is not None:
            groups.insert(0, reduced)
        for y in (
            proposal
            for group in groups
            if len(group) <= cfg.max_speakers
            for proposal in _repairs(dry, group, engine._pair_separator)
        ):
            found = _consider(engine, dry, old, y)
            if found is None:
                continue
            tracks, rem = found
            # The music track is a parallel view. Check the actual additive background.
            background = (
                residual
                + sum((c.audio for c in old), start=np.zeros_like(mix))
                - (dry - rem)
            )
            if not _retains_accompaniment(
                state.accompaniment_scaled, background, mix, rate
            ):
                continue
            tracks = [
                replace(c, origins=(*c.origins, MODEL_ID))
                if SUBSET_ORIGIN in c.origins
                else c
                for c in tracks
            ]
            engine._music_first_state = replace(
                state,
                route=ROUTE,
                accompaniment_reference_residual=residual,
                unresolved_overlap=False,
                overlap_residual_ratio=float(np.linalg.norm(rem) / np.linalg.norm(dry)),
            )
            return tracks, background
    except (BvrError, RuntimeError, ValueError, OSError, np.linalg.LinAlgError):
        return None
    return None
