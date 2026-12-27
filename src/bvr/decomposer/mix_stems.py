"""Independent remix buses. A parallel accompaniment estimate is a guide, not a stem to subtract blindly."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.signal import istft, stft

from ..errors import ModelError
from ..timeline import RenderMode, TimelineClip, TrackKind
from .types import _RenderedTrack

MusicHead = Callable[[np.ndarray], np.ndarray]


def _owned_music(
    guide: np.ndarray, remaining: np.ndarray, music_head: MusicHead
) -> np.ndarray:
    """Use the film music head to reject non-music in the guide. Transfer only energy present in the remainder."""
    size = len(guide)
    # Both the film model's reflected STFT and our projection need a real window on short tails.
    pad = max(0, 1024 - size)
    guide = np.pad(guide, (0, pad)) if pad else guide
    remaining = np.pad(remaining, (0, pad)) if pad else remaining
    proposal = music_head(guide)
    if proposal.shape != guide.shape or not np.isfinite(proposal).all():
        raise ModelError("影视音乐分离返回了无效波形")
    opts = {"nperseg": 512, "noverlap": 384}
    ref = stft(remaining, **opts)[2]
    candidate = stft(proposal, **opts)[2]
    # Least-squares *real* ratio mask clipped to [0, 1]. Avoid putting an already
    # assigned voice back, injecting a phase-inverted copy, or amplifying tiny bins.
    power = np.abs(ref) ** 2
    mask = np.clip((candidate * ref.conj()).real / np.maximum(power, 1e-18), 0, 1)
    return istft(ref * mask, **opts)[1][:size].astype(np.float32, copy=False)


def allocate_music(
    guide: np.ndarray, remaining: np.ndarray, rate: int, music_head: MusicHead
) -> np.ndarray:
    """Bound model memory independently of file duration; blend adjacent contextual estimates."""
    if guide.shape != remaining.shape or guide.ndim != 1 or rate < 1:
        raise ValueError("伴奏候选和剩余混音必须是同长度的单声道波形")
    result = np.zeros_like(guide, dtype=np.float32)
    core, context, overlap = 4 * rate, 2 * rate, max(1, rate // 4)
    for start in range(0, len(guide), core - overlap):
        end = min(len(guide), start + core)
        lo, hi = max(0, start - context), min(len(guide), end + context)
        if np.any(guide[lo:hi]):
            block = _owned_music(guide[lo:hi], remaining[lo:hi], music_head)[
                start - lo : end - lo
            ]
        else:
            block = np.zeros(end - start, dtype=np.float32)
        if start:
            n = min(overlap, len(block))
            weight = np.linspace(0, 1, n, dtype=np.float32)
            result[start : start + n] *= 1 - weight
            result[start : start + n] += block[:n] * weight
            result[start + n : end] = block[n:]
        else:
            result[start:end] = block
        if end == len(guide):
            break
    return result


def remix_tracks(
    tracks: list[_RenderedTrack], mix: np.ndarray, rate: int, music_head: MusicHead
) -> tuple[list[_RenderedTrack], list[str]]:
    """Keep foreground estimates intact; region views are not independent sources. Final background is filled at master rate."""
    foreground = [
        t
        for t in tracks
        if t.kind == TrackKind.SPEECH
        or (
            t.kind == TrackKind.MUSIC_VOCALS
            and t.render_mode == RenderMode.SEPARATED_STEM
        )
    ]
    warnings = [
        f"remix_region_not_a_stem:{t.track_id}"
        for t in tracks
        if t.kind in (TrackKind.MUSIC, TrackKind.MUSIC_VOCALS)
        and t.render_mode == RenderMode.REGION_SLICE
    ]
    guide = next(
        (
            t
            for t in tracks
            if t.kind == TrackKind.MUSIC and t.render_mode == RenderMode.SEPARATED_STEM
        ),
        None,
    )
    if guide is not None:
        remaining = mix.copy()
        for tr in foreground:
            remaining -= tr.audio
        music = allocate_music(guide.audio, remaining, rate, music_head)
        if np.any(music):
            foreground.append(
                replace(
                    guide,
                    audio=music,
                    models=(*guide.models, "bandit-v2-multilingual"),
                    notes=(
                        "film music head on the accompaniment guide; bounded projection onto the remaining mix",
                    ),
                )
            )
    # Keep even a quiet remainder: dropping it would break the additive contract.
    background = _RenderedTrack(
        "background",
        TrackKind.BACKGROUND,
        "Background and unassigned remainder",
        np.empty(0, np.float32),
        RenderMode.RESIDUAL_MIX,
        (TimelineClip(0, round(len(mix) * 1000 / rate), labels=("background",)),),
        notes=(
            "mono master minus all exported foreground and instrumental stems; may contain unresolved sources",
        ),
    )
    return [*foreground, background], warnings
