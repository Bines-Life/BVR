"""在两种独立复核中共享对原有单轨工程和混音标签的检查。"""

from __future__ import annotations

from math import isfinite

import numpy as np

from ..timeline import merge_intervals
from .context import _DecomposerContext
from .solo_turns import can_group_turns
from .types import _MusicFirstState, _SpeechCandidate


def _valid_frames(state: _MusicFirstState, n: int, rate: int) -> bool:
    """要有完整、逐格连续的混音标签。空模型输出不能证明没有歌唱。"""
    last = 0
    for frame in state.mixture_frames:
        if not isinstance(frame.events, tuple) or not isinstance(frame.scores, tuple):
            return False
        scores = dict(frame.scores)
        values = (
            frame.speech_probability,
            *scores.values(),
            *(p for _, p in frame.events),
        )
        if (
            not isfinite(frame.start)
            or not isfinite(frame.end)
            or not all(0 <= p <= 1 for p in values)
            or not any(values)
            or len(scores) != len(frame.scores)
            or round(frame.start * rate) != last
            or not last < round(frame.end * rate) <= n
            or not {"music", "singing"} <= scores.keys()
        ):
            return False
        last = round(frame.end * rate)
    return last == n and len(state.mixture_frames) >= 3


def single_music_track(
    engine: _DecomposerContext,
    mix: np.ndarray,
    tracks: list[_SpeechCandidate],
    *,
    explicit_pair: bool = False,
) -> tuple[_MusicFirstState, tuple[float, float]] | None:
    """只接纳未做过其他修复、原有一个连续发言区间的音乐优先结果。"""
    state = engine._music_first_state
    cfg, rate = engine.config, engine.sample_rate
    if (
        state is None
        or state.route != "turn_grouping"
        or len(tracks) != 1
        or cfg.single != "all"
        or cfg.cinematic_vocals
        or cfg.gallery_guided
        or not cfg.enable_music_separation
        or not cfg.enable_blind_speaker_separation
        or cfg.max_speakers < 2
        or not 3 * rate <= len(mix) <= 8 * rate
        or not state.music_intervals
        or state.vocal_music_intervals
        or state.singing_rendered is not None
        or state.transferred_singing_intervals
        or state.verified_overlap_intervals
        or state.spatial_overlap_intervals
        or state.accompaniment_reference_residual is not None
        or any(v for k, v in vars(state).items() if k.startswith("soundtrack_"))
        or state.unclassified_intervals
        or state.unresolved_overlap
        or state.conservative_embedding_fallbacks
        or tracks[0].identity_ambiguous
        or tracks[0].speaker_id
        or engine._blind_separator is None
        or engine._semantic is None
        or not can_group_turns(engine, explicit_pair=explicit_pair)
        or not engine._has_identity_models()
    ):
        return None
    spans = merge_intervals((s, e) for s, e, _ in tracks[0].clips)
    if len(spans) != 1 or spans != merge_intervals(state.speech_intervals):
        return None
    old, bed = tracks[0].audio, state.accompaniment_scaled
    if any(
        y.shape != mix.shape or not np.isfinite(y).all()
        for y in (old, bed, state.vocals_scaled)
    ):
        return None
    try:
        if not _valid_frames(state, len(mix), rate):
            return None
    except (TypeError, ValueError, OverflowError):
        # 不完整的标签对或非数值分数不提供复核依据。
        return None
    return state, spans[0]
