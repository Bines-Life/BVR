"""Replace turn slices only inside independently verified speech-over-music intervals."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from itertools import pairwise
from math import ceil

import numpy as np

from ..audio import MasterAudio, _resample, remove_dc
from ..timeline import merge_intervals
from .audio_ops import _fade_regions
from .constants import _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
from .context import _DecomposerContext
from .music_first_turns import _signal_residual_ratio
from .music_overlap_evidence import verified_music_pair
from .music_overlap_render import MusicEdits
from .music_overlap_tracks import assign_pair
from .stereo_validation import _simultaneous
from .types import _MusicFirstState, _SpeechCandidate


def _blocks(
    tracks: list[_SpeechCandidate], state: _MusicFirstState, n: int, rate: int
) -> Iterator[tuple[int, int, int, int]]:
    # Sweep the three sets of disjoint intervals. Keep speech+music but never
    # include identified singing or unclassified audio, even in model context.
    endpoints: dict[float, int] = {}
    speech = (
        (max(0, s - 0.20), min(n / rate, e + 0.20))
        for t in tracks
        for s, e, _ in t.clips
    )
    for bit, spans in (
        (1, speech),
        (2, state.music_intervals),
        (4, (*state.vocal_music_intervals, *state.unclassified_intervals)),
    ):
        for s, e in merge_intervals(spans):
            for t in (s, e):
                endpoints[t] = endpoints.get(t, 0) ^ bit
    mask = 0
    since = 0.0
    for e in sorted(endpoints):
        s, since = since, e
        previous = mask
        mask ^= endpoints[e]
        if previous != 3:
            continue
        start, end = round(s * rate), round(e * rate)
        if end - start < round(2 * rate):
            continue
        cuts = (
            np.linspace(start, end, ceil((end - start) / (8 * rate)) + 1)
            .round()
            .astype(int)
        )
        for lo, hi in pairwise(cuts):
            yield int(lo), int(hi), max(start, int(lo) - rate), min(end, int(hi) + rate)


def recover_music_overlap(
    engine: _DecomposerContext,
    master: MasterAudio,
    mix: np.ndarray,
    gain: float,
    tracks: list[_SpeechCandidate],
    residual: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray]:
    state = engine._music_first_state
    cfg = engine.config
    rate = engine.sample_rate
    if (
        state is None
        or state.route not in ("turn_grouping", "overlap_separation")
        or not tracks
        or cfg.num_speakers == 1
        or cfg.max_speakers < 2
        or not cfg.enable_blind_speaker_separation
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enforce_extraction_consistency
        or cfg.continuous_sepformer_stems
        or engine._blind_separator is None
        or engine._semantic is None
    ):
        return tracks, residual
    retry = state.route == "overlap_separation"
    if retry and (
        not state.unresolved_overlap
        or (state.overlap_residual_ratio or 0.0) < 0.45
        or master.channels != 2
    ):
        return tracks, residual
    blocks = list(_blocks(tracks, state, len(mix), rate))
    if not blocks:
        return tracks, residual
    side = None
    if master.channels == 2:
        diff = _resample(
            0.5 * (master.samples[:, 0] - master.samples[:, 1]),
            master.sample_rate,
            rate,
        )
        if len(diff) == len(mix):
            side = remove_dc(diff) * gain
    edits = MusicEdits(tracks, residual, state.accompaniment_scaled, rate)
    accepted: list[tuple[float, float]] = []
    spatial: list[tuple[float, float]] = []
    for lo, hi, start, end in blocks:
        pair = verified_music_pair(
            engine,
            mix[start:end],
            None if side is None else side[start:end],
            state.vocals_scaled[start:end],
            state.accompaniment_scaled[start:end],
        )
        core = slice(lo - start, hi - start)
        if (
            pair is None
            or (retry and not pair.spatial)
            or not _simultaneous(
                pair.speakers[0].audio[core], pair.speakers[1].audio[core], rate
            )
        ):
            continue
        order = assign_pair(
            engine, edits.tracks, pair.speakers, edits.anchors, lo, hi, lo - start
        )
        if order is None:
            continue
        edits.apply(pair, order, lo, hi, start)
        accepted.append((lo / rate, hi / rate))
        if pair.spatial:
            spatial.append((lo / rate, hi / rate))
    if accepted:
        # Score the entire recording against the original, independent vocal
        # estimate. Comparing to our two new stems' own sum would hide misses.
        expected = _fade_regions(
            state.vocals_scaled, rate, state.speech_intervals, fade_ms=cfg.fade_ms
        )
        extracted = np.zeros_like(mix)
        for candidate in edits.tracks:
            extracted += candidate.audio
        ratio = _signal_residual_ratio(expected, extracted)
        engine._music_first_state = replace(
            state,
            route="verified_overlap",
            accompaniment_scaled=edits.bed,
            overlap_residual_ratio=ratio,
            unresolved_overlap=(
                ratio > _MUSIC_FIRST_MAX_OVERLAP_RESIDUAL_RATIO
                or (state.unresolved_overlap and state.overlap_residual_ratio is None)
            ),
            verified_overlap_intervals=tuple(merge_intervals(accepted)),
            spatial_overlap_intervals=tuple(merge_intervals(spatial)),
            background_models=tuple(
                dict.fromkeys((*state.background_models, "sepformer-libri3mix"))
            ),
        )
    return edits.tracks, edits.residual
