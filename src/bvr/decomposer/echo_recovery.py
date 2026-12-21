"""Separate direct speech first, then render each verified speaker with their reflections."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..audio import MasterAudio, _resample, normalize_level, remove_dc
from ..errors import BvrError
from ..timeline import merge_intervals
from .context import _DecomposerContext
from .direct_sources import source_proposals
from .echo_evidence import guide_order, preserves_echo_guides, reflection_exceptions
from .echo_filter import EchoPath, estimate_echo
from .echo_spatial import spatial_fit
from .shift_consensus import separation_views, stable_groups
from .stereo_recovery import STEREO_ORIGIN, _restore_turn_edges
from .stereo_validation import _speech_excerpts
from .sung_evidence import consistent_role, correlation
from .types import _SpeechCandidate

ORIGIN = "echo:verified_speech"


def _isolated_dry(engine, x, old, path, prepared):
    rate = engine.sample_rate
    suspect = reflection_exceptions(old, x, path, rate)
    if suspect is None:
        return None
    c = engine._analyze_candidate(x, ORIGIN)
    if c is None:
        return None
    vectors = _speech_excerpts(engine, c)
    c = _restore_turn_edges(c, x, rate, engine.config.fade_ms)
    if (
        vectors is None
        or np.min(vectors @ vectors.T) < engine._engine_config.match_threshold
    ):
        return None
    if suspect:
        if engine._extractor is None or not engine.config.enable_target_extraction:
            return None
        # The old separator produced a phrase that is not well explained by
        # delayed taps. Ask a different model for the primary voice using
        # speech strictly outside the disputed times. It must reproduce those
        # phrases themselves before the extra track can be retired.
        usable = np.zeros(len(x), dtype=bool)
        for a, b, _ in c.clips:
            usable[round(a * rate) : round(b * rate)] = True
        for lo, hi in suspect:
            usable[max(0, lo - rate // 4) : hi + rate // 4] = False
        cue = x[usable][: 5 * rate]
        if len(cue) < 3 * rate:
            return None
        check = engine._extractor.extract(x, reference=normalize_level(cue))
        if correlation(check, x) < 0.94 or any(
            correlation(check[lo:hi], x[lo:hi]) < 0.94 for lo, hi in suspect
        ):
            return None
        c = replace(c, origins=(*c.origins, "voxlock:confirmed_disputed_echo"))
    # A stable second waveform is a veto, even when it is too short for an
    # independent speaker ID. An echo signature alone cannot certify one voice.
    size = 8 * rate
    starts = (
        np.linspace(0, max(0, len(x) - size), max(1, int(np.ceil(len(x) / size))))
        .round()
        .astype(int)
    )
    for start in starts:
        z = x[start : start + size]
        views = prepared if prepared is not None else separation_views(engine, z)
        if (
            not views
            or stable_groups(views, z, 2, rate)
            or stable_groups(views, z, 3, rate)
        ):
            return None
    engine._assign_known_identities([c])
    return [c]


def _render(c: _SpeechCandidate, path: EchoPath, rate: int):
    duration = len(c.audio) / rate
    spans = merge_intervals(
        (a + lag / rate, min(duration, b + lag / rate))
        for a, b, _ in c.clips
        for lag in (0, *(k for k, _ in path.taps))
    )
    return replace(
        c,
        audio=path.apply(c.audio),
        clips=tuple((a, b, c.confidence) for a, b in spans),
        origins=tuple(dict.fromkeys((ORIGIN, *c.origins))),
    )


def recover_echo(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    old: list[_SpeechCandidate],
    residual: np.ndarray,
):
    cfg = engine.config
    rate = engine.sample_rate
    if (
        master.channels not in (1, 2)
        or cfg.max_speakers < 2
        or cfg.num_speakers != -1
        or engine._music_first_state is not None
        or engine._semantic is None
        or engine._blind_separator is None
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or any(STEREO_ORIGIN in c.origins for c in old)
    ):
        return None
    try:
        path = estimate_echo(mix, rate)
        if path is None:
            return None
        dry = path.invert(mix)
        if not consistent_role(engine, dry, "speech"):
            return None
        dry_guides = [replace(g, audio=path.invert(g.audio)) for g in old]
        for parts, views in source_proposals(engine, dry, dry_guides, 2):
            if parts is None:
                parts = _isolated_dry(engine, dry, old, path, views)
            if parts and len(parts) <= cfg.max_speakers:
                try:
                    accepted = _verify_wet(
                        master, mix, gain, old, residual, parts, path, rate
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
        return None
    except (BvrError, RuntimeError, OSError, ValueError, np.linalg.LinAlgError):
        return None


def _verify_wet(master, mix, gain, old, residual, parts, path, rate):
    wet = [_render(c, path, rate) for c in parts]
    rem = mix - sum((c.audio for c in wet), start=np.zeros_like(mix))
    power = np.linalg.norm(mix)
    if np.linalg.norm(rem) > 0.23 * power or (
        len(wet) == len(old) and np.linalg.norm(rem) > 0.75 * np.linalg.norm(residual)
    ):
        return None
    if {c.speaker_id for c in old if c.speaker_id} - {c.speaker_id for c in wet}:
        return None
    if len(wet) > 1 and not preserves_echo_guides(old, wet, parts, path, rate):
        return None
    if len(wet) == 1 and any(
        c.speaker_id and c.speaker_id != wet[0].speaker_id for c in old
    ):
        return None
    if master.channels == 2:
        side = gain * remove_dc(
            _resample(
                (master.samples[:, 0] - master.samples[:, 1]) * 0.5,
                master.sample_rate,
                rate,
            )
        )
        if np.linalg.norm(side) > 0.04 * power and not spatial_fit(
            side, parts, path, rate
        ):
            return None
    return guide_order(old, wet), rem
