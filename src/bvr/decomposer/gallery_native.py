"""Corroborate identities on native SepFormer tracks with the input's upper band."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter

from ..audio import normalize_level
from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..timeline import merge_intervals
from ..types import RecognitionStatus
from .audio_ops import _fade_regions
from .constants import _WINDOWED_SEPARATION_WINDOW_SECONDS
from .context import _DecomposerContext
from .gallery_overlap import _speech_band, share_upper_band
from .gallery_rate import _Match, _matrix, _probe, rate_masks
from .types import _SpeechCandidate

_ID = RecognitionStatus.IDENTIFIED
_UNKNOWN = RecognitionStatus.UNKNOWN
_WAVE_FLOOR = float(np.sqrt(0.5))


def _observations(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    tracks: list[_SpeechCandidate],
) -> list[_Match]:
    result = []
    for tr in tracks:
        vote = _probe(engine, profiles, tr)
        if vote is None:
            return []
        result.append(vote)
    return result


def _alignment(scores: np.ndarray, i: int, j: int, floor: float, margin: float) -> bool:
    rival = max(np.max(np.delete(scores[i], j)), np.max(np.delete(scores[:, j], i)))
    return bool(scores[i, j] >= max(floor, rival + margin))


def _set_name(track: _SpeechCandidate, vote: _Match, model: str) -> _SpeechCandidate:
    return replace(
        track,
        speaker_id=vote.top,
        display_name=vote.display_name,
        identity_score=vote.score,
        identity_model=model,
        identity_ambiguous=False,
    )


def _consistent_claim(raw: _Match, wide: _Match, shifted: _Match) -> bool:
    return (
        raw.top == wide.top == shifted.top
        and wide.status is _ID
        and shifted.status is _ID
        and (wide.supported or shifted.supported)
    )


def _distinct_claim(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    views: tuple[list[_Match], ...],
    i: int,
    j: int,
) -> bool:
    raw, wide, shifted = views
    owner = wide[i].top
    if not _consistent_claim(raw[i], wide[i], shifted[j]):
        return False
    proto = next(v for row, v in profiles.profiles if row["id"] == owner)
    for votes, index in ((raw, i), (wide, i), (shifted, j)):
        scores = [float(l2_normalize(v.vector) @ proto) for v in votes]
        if (
            scores[index]
            < max(scores[:index] + scores[index + 1 :])
            + engine._identity_config.match_margin
        ):
            return False
    return True


def _dominant_samples(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    pieces: list[_SpeechCandidate],
    owner: str,
    *,
    check_overlap: bool,
) -> list[bool]:
    """Score two disjoint excerpts in which different fragments dominate."""
    cfg, rate = engine._identity_config, engine.sample_rate
    audio = np.stack([t.audio for t in pieces]).astype(np.float64)
    width = max(1, round(0.02 * rate))
    power = np.maximum(uniform_filter1d(audio**2, width, axis=1), 0.0)
    audible = power > 0.01 * power.max(axis=1, keepdims=True)
    minimum = round(cfg.min_speech_seconds * rate)
    if check_overlap:
        common = audible.all(axis=0)
        if np.count_nonzero(common) < minimum:
            return []
        # Require shared *waveform* in the audible overlap. Similar timbre alone
        # can make two distinct people win the same gallery name at both rates.
        cross = uniform_filter1d(audio[0] * audio[1], width)
        coherent = cross >= _WAVE_FLOOR * np.sqrt(power[0] * power[1])
        weight = np.minimum(power[0], power[1])
        if weight[common & coherent].sum() <= 0.5 * weight[common].sum():
            return []
    accepted = []
    mixture = audio.sum(axis=0)
    for i in (0, 1):
        excerpt = mixture[audible[i] & (power[i] >= 2 * power[1 - i])]
        if len(excerpt) < minimum:
            return []
        vector = engine._identity_embedder.embed(
            normalize_level(
                excerpt,
                target_rms_dbfs=cfg.target_rms_dbfs,
                peak_ceiling_dbfs=cfg.peak_ceiling_dbfs,
            ),
            rate,
        )
        ranked = profiles.search(vector, top_k=2)
        decision = decide_match(ranked, cfg)
        gap = profiles.enrollment_margin(vector, owner)
        if (
            ranked[0]["speaker_id"] != owner
            or decision.margin is None
            or decision.margin < cfg.match_margin
            or gap is None
            or gap < cfg.match_margin
        ):
            return []
        accepted.append(decision.status is _ID)
    return accepted


def _join_registered_fragments(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    stems: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
    views: tuple[list[_Match], ...],
    order: list[int],
    aligned: list[bool],
) -> list[_SpeechCandidate] | None:
    if (
        len(stems) != 3
        or len(alternate) != 3
        or not all(aligned)
        or engine.config.num_speakers not in (-1, 2)
    ):
        return None
    raw, wide, shifted = views
    cfg = engine._identity_config
    for group in combinations(range(3), 2):
        owner = wide[group[0]].top
        if not all(
            wide[i].top == owner
            and _consistent_claim(raw[i], wide[i], shifted[order[i]])
            and stems[i].speaker_id in (None, owner)
            for i in group
        ):
            continue
        k = next(i for i in range(3) if i not in group)
        peer = stems[k]
        j = order[k]
        if (
            wide[k].top != owner
            and _distinct_claim(engine, profiles, views, k, j)
            and peer.speaker_id in (None, wide[k].top)
        ):
            peer = _set_name(peer, wide[k], cfg.embedding_model)
        elif (
            peer.speaker_id is None and wide[k].status is shifted[j].status is _UNKNOWN
        ):
            similarity = float(
                l2_normalize(wide[k].vector) @ l2_normalize(shifted[j].vector)
            )
            if similarity < max(wide[k].score, shifted[j].score) + cfg.match_margin:
                continue
            peer = replace(
                peer, identity_model=cfg.embedding_model, identity_ambiguous=False
            )
        else:
            continue
        pieces = [stems[i] for i in group]
        other = [alternate[order[i]] for i in group]
        native_votes = _dominant_samples(
            engine, profiles, pieces, owner, check_overlap=True
        )
        if not native_votes:
            continue
        other_votes = _dominant_samples(
            engine, profiles, other, owner, check_overlap=False
        )
        if not other_votes or not all(
            a or b for a, b in zip(native_votes, other_votes, strict=True)
        ):
            continue
        intervals = merge_intervals((a, b) for tr in pieces for a, b, _ in tr.clips)
        audio = pieces[0].audio + pieces[1].audio
        confidence = min(tr.confidence for tr in pieces)
        merged = _SpeechCandidate(
            audio,
            tuple((a, b, confidence) for a, b in intervals),
            engine._embed_track(audio, intervals),
            confidence,
            ("sepformer:gallery_registered_fragments",),
        )
        vote = _probe(engine, profiles, merged)
        if vote is not None and vote.top == owner and vote.supported:
            return sorted(
                [_set_name(merged, vote, cfg.embedding_model), peer],
                key=lambda tr: tr.start,
            )
    return None


def recover_native_identities(
    engine: _DecomposerContext,
    speech: np.ndarray,
    previous: list[_SpeechCandidate],
    profiles: GallerySearchSnapshot,
) -> list[_SpeechCandidate] | None:
    rate, cfg = engine.sample_rate, engine._identity_config
    if (
        len(previous) not in (2, 3)
        or len(profiles) < 3
        or engine.config.continuous_sepformer_stems
        or len(speech) > round(_WINDOWED_SEPARATION_WINDOW_SECONDS * rate)
        or all(tr.speaker_id for tr in previous)
        or any(tr.origins != ("sepformer:sepformer_3mix",) for tr in previous)
    ):
        return None
    band = butter(4, (2200, 3650), fs=rate, btype="bandpass", output="sos")
    stems = np.stack([tr.audio for tr in previous])
    remainder = speech - stems.sum(axis=0)
    # Unexplained speech and background compete with each stem for the
    # observed high frequencies. Only add a stem's share inside its clips.
    additions = share_upper_band(
        remainder - _speech_band(remainder), np.vstack((stems, remainder)), band, rate
    )
    restored = []
    for tr, high in zip(previous, additions[:-1], strict=True):
        intervals = [(a, b) for a, b, _ in tr.clips]
        audio = tr.audio + _fade_regions(
            high, rate, intervals, fade_ms=engine.config.fade_ms
        )
        restored.append(
            replace(
                tr,
                audio=audio,
                embedding=engine._embed_track(audio, intervals),
                origins=(*tr.origins, "gallery:upper_band_identity"),
            )
        )
    raw = _observations(engine, profiles, previous)
    wide = _observations(engine, profiles, restored)
    if (
        not raw
        or not wide
        or not any(
            tr.speaker_id is None and a.top == b.top and b.status is _ID
            for tr, a, b in zip(previous, raw, wide, strict=True)
        )
    ):
        return None
    alternate = rate_masks(engine, speech, band, alternate=True)
    if len(alternate) < 2:
        return None
    shifted = _observations(engine, profiles, alternate)
    if not shifted:
        return None
    wave = _matrix(previous, voice=False) @ _matrix(alternate, voice=False).T
    voice = (
        np.stack([l2_normalize(v.vector) for v in wide])
        @ np.stack([l2_normalize(v.vector) for v in shifted]).T
    )
    order = wave.argmax(axis=1).tolist()
    aligned = [
        _alignment(wave, i, j, _WAVE_FLOOR, cfg.match_margin)
        and _alignment(voice, i, j, cfg.match_threshold, cfg.match_margin)
        for i, j in enumerate(order)
    ]
    views = (raw, wide, shifted)
    joined = _join_registered_fragments(
        engine, profiles, restored, alternate, views, order, aligned
    )
    if joined is not None:
        return joined
    accepted = list(previous)
    reserved = {tr.speaker_id for tr in previous}
    for i, j in enumerate(order):
        if (
            aligned[i]
            and previous[i].speaker_id is None
            and wide[i].top not in reserved
            and _distinct_claim(engine, profiles, views, i, j)
        ):
            accepted[i] = _set_name(restored[i], wide[i], cfg.embedding_model)
            reserved.add(wide[i].top)
    if all(a is b for a, b in zip(accepted, previous, strict=True)):
        return None
    return accepted
