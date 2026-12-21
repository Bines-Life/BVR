"""Verify the audio kept in meeting tracks, after fades and speech activity cuts."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..audio import normalize_level
from .activity_identity import holds_identity
from .audio_ops import _fade_regions, _frame_activity_intervals
from .echo_evidence import guide_order
from .four_activity import explains
from .guide_coverage import accounted_speech
from .sung_evidence import consistent_role
from .turn_sources import check_pairs

ORIGIN = "mono:verified_overlap_turns"


def render_turns(engine, signals):
    rate = engine.sample_rate
    tracks = []
    for signal in signals:
        c = engine._analyze_candidate(signal, ORIGIN)
        if c is None:
            return None
        # The detectors have heard these same voices on solo and overlapping
        # words. VAD on an individual quiet estimate may omit a whole phrase.
        spans = _frame_activity_intervals(
            signal,
            rate,
            frame_ms=32,
            hop_ms=16,
            relative_floor_db=38,
            absolute_floor_dbfs=-60,
            min_duration_seconds=0.06,
            merge_gap_seconds=0.14,
        )
        if not spans:
            return None
        tracks.append(
            replace(
                c,
                audio=_fade_regions(signal, rate, spans, fade_ms=engine.config.fade_ms),
                clips=tuple((s, t, c.confidence) for s, t in spans),
            )
        )
    return tracks


def isolated(engine, tracks):
    rate = engine.sample_rate
    y = np.stack([c.audio for c in tracks])
    power = uniform_filter1d(y * y, size=2 * round(0.02 * rate) + 1, axis=1)
    audible = power > 0.005 * power.max(axis=1, keepdims=True)
    for offset in (0, round(0.8 * rate)):
        result = engine._diarizer.local_activity(
            [normalize_level(c.audio) for c in tracks], offset
        )
        if result is None:
            return False
        rows, centers, hop = result
        on = audible[:, centers]
        if np.any(((rows.sum(2) >= 2) & on).sum(1) * hop > 0.10):
            return False
        # Use the same held-out identity test and thresholds, only enrolling
        # voiced frames with audible energy on that actual exported channel.
        if not holds_identity(engine, tracks, rows * on[:, :, None], centers, hop):
            return False
    return True


def eligible(engine, mix, old):
    cfg, rate = engine.config, engine.sample_rate
    return not (
        engine._music_first_state is not None
        or cfg.num_speakers != -1
        or engine._gallery is not None
        or not cfg.enable_blind_speaker_discovery
        or not cfg.enable_blind_speaker_separation
        or cfg.continuous_sepformer_stems
        or not cfg.enforce_extraction_consistency
        or any(c.speaker_id or c.identity_ambiguous for c in old)
        or rate != 16000
        or not 2 * rate <= len(mix) <= 8.5 * rate
        or engine._diarizer is None
        or engine._semantic is None
        or engine._blind_separator is None
        or engine._pair_separator is None
        or not engine._pair_separator.available
        or engine._wideband is None
        or not engine._wideband.available
    )


def verified_export(engine, mix, old, tracks, support):
    z = np.stack([c.audio for c in tracks])
    empty = np.zeros_like(mix)
    if (
        not explains(mix, z, engine.sample_rate)
        or not accounted_speech(old, tracks, empty, empty, engine.sample_rate)
        or not all(consistent_role(engine, c.audio, "speech") for c in tracks)
        or not isolated(engine, tracks)
        or not check_pairs(engine, mix, z, support)
    ):
        return None
    return guide_order(old, tracks), mix - z.sum(0)
