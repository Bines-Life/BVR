"""Cross-check short speaker masks and their gallery claims at two input rates."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.signal import resample_poly

from ..embedding import l2_normalize
from ..gallery import GallerySearchSnapshot, decide_match
from ..types import RecognitionStatus
from .context import _DecomposerContext
from .gallery_guidance import _analyze_local_track, _covers_existing
from .gallery_overlap import _calibrated_masks
from .types import _SpeechCandidate

_ORIGIN = "sepformer:gallery_rate_pair"


def rate_masks(
    engine: _DecomposerContext, speech: np.ndarray, band: np.ndarray, *, alternate: bool
) -> list[_SpeechCandidate]:
    model_input = resample_poly(speech, 5, 4) if alternate else speech
    masks = _calibrated_masks(engine, model_input, band)
    if alternate:
        masks = resample_poly(masks, 4, 5, axis=1)[:, : len(speech)]
    level = 0.075 * np.linalg.norm(speech)
    tracks = []
    for mask in masks:
        if np.linalg.norm(mask) > level:
            c = _analyze_local_track(
                engine, mask, _ORIGIN if alternate else "sepformer:gallery_pair"
            )
            if c is not None:
                tracks.append(c)
    return tracks


def _matrix(tracks: list[_SpeechCandidate], *, voice: bool) -> np.ndarray:
    rows = np.stack([c.embedding if voice else c.audio for c in tracks])
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class _Match:
    top: str
    status: RecognitionStatus
    supported: bool


class _Cohort:
    def __init__(self, profiles: GallerySearchSnapshot) -> None:
        self.profiles = profiles
        self.names = [row["id"] for row, _ in profiles.profiles]
        self.prototypes = np.stack([vector for _, vector in profiles.profiles])
        self.mean = self.prototypes.mean(axis=0)
        centered = self.prototypes - self.mean
        self.centered = centered / np.maximum(
            np.linalg.norm(centered, axis=1, keepdims=True), 1e-12
        )

    def probe(self, engine: _DecomposerContext, c: _SpeechCandidate) -> _Match | None:
        """Test the raw gallery winner in both the original and centered spaces."""
        vector = engine._track_identity_embedding(c)
        if vector is None:
            return None
        cfg = engine._identity_config
        ranked = self.profiles.search(vector, top_k=2)
        decision = decide_match(ranked, cfg)
        owner = ranked[0]["speaker_id"]
        if decision.status is not RecognitionStatus.IDENTIFIED:
            return _Match(owner, decision.status, False)
        if len(self.names) <= 2:
            return _Match(owner, decision.status, True)
        query = l2_normalize(vector)
        delta = query - self.mean
        # Shared channel and corpus characteristics can inflate the cosine to
        # every prototype. The raw score remains the reported gallery score.
        fused = (
            self.prototypes @ query
            + self.centered @ delta / max(float(np.linalg.norm(delta)), 1e-12)
        ) / 2
        i = self.names.index(owner)
        supported = (
            fused[i] >= decision.threshold
            and fused[i] - np.max(np.delete(fused, i)) >= cfg.match_margin
        )
        return _Match(owner, decision.status, bool(supported))


def recover_rate_pair(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    *,
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    alternative = rate_masks(engine, speech, band, alternate=True)
    if len(alternative) != 2:
        return None
    return _verified_pair(
        engine,
        _Cohort(profiles),
        speech,
        stems,
        alternative,
        previous,
        allow_turn_merges,
    )


def _verified_pair(
    engine: _DecomposerContext,
    cohort: _Cohort,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    alternative: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    allow_turn_merges: bool,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    profiles = cohort.profiles
    wave = _matrix(stems, voice=False) @ _matrix(alternative, voice=False).T
    order = np.argmax(wave, axis=1)
    if order[0] == order[1]:
        return None
    alternative = [alternative[i] for i in order]
    margin = engine._engine_config.match_margin
    for scores, minimum in (
        (wave[:, order], np.sqrt(0.5)),
        (
            _matrix(stems, voice=True) @ _matrix(alternative, voice=True).T,
            engine._engine_config.match_threshold,
        ),
    ):
        same = np.diag(scores)
        if min(same) < minimum or min(same) - max(scores[0, 1], scores[1, 0]) < margin:
            return None
    tracks = [replace(c, origins=(_ORIGIN,)) for c in stems]
    engine._assign_known_identities(tracks, snapshot=profiles)
    probes = []
    for track, other in zip(tracks, alternative, strict=True):
        first = cohort.probe(engine, track)
        second = cohort.probe(engine, other)
        if first is None or second is None or track.identity_model is None:
            return None
        probes.append((first, second))
        if (
            first.top == second.top == track.speaker_id
            and first.status is second.status is RecognitionStatus.IDENTIFIED
            and (first.supported or second.supported)
        ):
            continue
        track.speaker_id = track.display_name = None
        track.identity_score = None
        track.identity_ambiguous = any(
            p.status is not RecognitionStatus.UNKNOWN for p in (first, second)
        )
    names = {c.speaker_id for c in tracks if c.speaker_id is not None}
    old_names = {c.speaker_id for c in previous if c.speaker_id is not None}
    if not names or (len(previous) >= 2 and not old_names < names):
        return None
    if old_names - names:
        # Retire a single unsupported claim only when its waveform follows
        # the independently recovered anonymous speaker in both estimates.
        if len(previous) != 1 or len(names) != 1 or len(profiles) <= 2:
            return None
        source = previous[0]
        prior = cohort.probe(engine, source)
        if prior is None or (prior.top == source.speaker_id and prior.supported):
            return None
        unknown = next(i for i, c in enumerate(tracks) if c.speaker_id is None)
        if any(p.top == source.speaker_id for p in probes[unknown]):
            return None
        for estimates in (stems, alternative):
            corr = (_matrix([source], voice=False) @ _matrix(estimates, voice=False).T)[
                0
            ]
            if corr[unknown] < max(np.sqrt(0.5), corr[1 - unknown] + margin):
                return None
    residual = speech - tracks[0].audio - tracks[1].audio
    if np.linalg.norm(residual) > 0.42 * np.linalg.norm(speech) or not _covers_existing(
        previous, tracks, engine.sample_rate, align_to_clips=allow_turn_merges
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual


def recover_split_voice(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    stems: list[_SpeechCandidate],
    old: _SpeechCandidate,
    band: np.ndarray,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    """Recover a second person when two masks contain the same registered voice."""
    cohort = _Cohort(profiles)
    claims: dict[str, list[int]] = {}
    for i, stem in enumerate(stems):
        match = cohort.probe(engine, stem)
        if match is not None and match.status is RecognitionStatus.IDENTIFIED:
            claims.setdefault(match.top, []).append(i)
    for owner, indices in claims.items():
        if len(indices) == 2:
            break
    else:
        return None
    if owner == old.speaker_id:
        return None
    left, right = indices
    survivor = next(i for i in range(3) if i not in indices)
    cfg = engine._engine_config
    voices = _matrix(stems, voice=True)
    if voices[left] @ voices[right] < max(
        cfg.match_threshold, max(voices[indices] @ voices[survivor]) + cfg.match_margin
    ):
        return None
    combined = _analyze_local_track(
        engine, stems[left].audio + stems[right].audio, _ORIGIN
    )
    if combined is None:
        return None
    pair = [stems[survivor], combined]
    waves = _matrix(pair, voice=False)
    prior = (waves @ _matrix([old], voice=False).T)[:, 0]
    if prior[0] < max(np.sqrt(0.5), prior[1] + cfg.match_margin):
        return None
    alternate = rate_masks(engine, speech, band, alternate=True)
    if len(alternate) < 2:
        return None
    # A single channel at the other rate must independently explain the sum.
    # Check the leftover waveform as well to protect a genuine third voice.
    cross = waves @ _matrix(alternate, voice=False).T
    order = np.argmax(cross, axis=1)
    if order[0] == order[1]:
        return None
    other, target = (alternate[i] for i in order)
    if np.linalg.norm(speech - other.audio - target.audio) > 0.18 * np.linalg.norm(
        speech
    ):
        return None
    for estimate in (combined, target):
        vote = cohort.probe(engine, estimate)
        if vote is None or vote.top != owner or not vote.supported:
            return None
    result = _verified_pair(engine, cohort, speech, pair, [other, target], [old], False)
    if result is None:
        return None
    tracks, residual = result
    names = {c.speaker_id for c in tracks}
    if owner not in names or (
        old.speaker_id is not None and old.speaker_id not in names
    ):
        return None
    for track in tracks:
        track.origins += ("gallery:rejoined_voice",)
    return tracks, residual


def _next_voice(
    engine: _DecomposerContext,
    cohort: _Cohort,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
    taken: dict[str, np.ndarray],
    mixture_level: float,
) -> tuple[str, np.ndarray] | None:
    if not native or not alternate:
        return None
    wave = _matrix(native, voice=False) @ _matrix(alternate, voice=False).T
    voice = _matrix(native, voice=True) @ _matrix(alternate, voice=True).T
    choices: dict[str, tuple[float, np.ndarray]] = {}
    duplicates = set()
    for i, j in enumerate(np.argmax(wave, axis=1)):
        if (
            wave[i, j] < np.sqrt(0.5)
            or np.argmax(wave[:, j]) != i
            or voice[i, j] < engine._engine_config.match_threshold
        ):
            continue
        first = cohort.probe(engine, native[i])
        second = cohort.probe(engine, alternate[j])
        if (
            first is None
            or second is None
            or first.top in taken
            or first.top != second.top
            or first.status is not RecognitionStatus.IDENTIFIED
            or second.status is not RecognitionStatus.IDENTIFIED
            or not (first.supported or second.supported)
        ):
            continue
        if first.top in choices:
            duplicates.add(first.top)
            continue
        audio = (native[i].audio + alternate[j].audio) * 0.5
        # Prefer a repeatable voice that explains appreciable mixture energy
        # before probing weaker speakers in the remaining speech.
        rank = float(
            wave[i, j] * voice[i, j] * np.sqrt(np.linalg.norm(audio) / mixture_level)
        )
        choices[first.top] = rank, audio
    for name in duplicates:
        del choices[name]
    if not choices:
        return None
    owner = max(choices, key=lambda name: choices[name][0])
    return owner, choices[owner][1]


def _anonymous_tail(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    residual: np.ndarray,
    native: list[_SpeechCandidate],
    alternate: list[_SpeechCandidate],
    mixture_level: float,
) -> _SpeechCandidate | None:
    """Verify one remaining voice against the two masks and the rendered stem."""
    direction = residual / max(float(np.linalg.norm(residual)), 1e-12)
    estimates = []
    for group in (native, alternate):
        if not group:
            return None
        corr = _matrix(group, voice=False) @ direction
        best = int(np.argmax(corr))
        if corr[best] < np.sqrt(0.5) or (
            len(corr) > 1
            and corr[best] - max(np.delete(corr, best))
            < engine._engine_config.match_margin
        ):
            return None
        estimates.append(group[best])
    wave = _matrix(estimates, voice=False)
    if wave[0] @ wave[1] < np.sqrt(0.5):
        return None
    audio = (estimates[0].audio + estimates[1].audio) * 0.5
    track = _analyze_local_track(engine, audio, "sepformer:gallery_rate_recursive")
    if track is None or np.linalg.norm(residual - track.audio) > 0.18 * mixture_level:
        return None
    cfg = engine._identity_config
    vectors = []
    impostor = -1.0
    for probe in (*estimates, track):
        vector = engine._track_identity_embedding(probe)
        if vector is None or (
            probe is not track and engine._stem_identity_views(probe) is None
        ):
            return None
        ranked = profiles.search(vector, top_k=2)
        if decide_match(ranked, cfg).status is RecognitionStatus.IDENTIFIED:
            return None
        impostor = max(impostor, ranked[0]["score"])
        vectors.append(l2_normalize(vector))
    same = min(float(a @ b) for a, b in combinations(vectors, 2))
    if same < max(cfg.match_threshold, impostor + cfg.match_margin):
        return None
    track.origins += ("gallery:anonymous_remainder",)
    return track


def recover_rate_crowd(
    engine: _DecomposerContext,
    profiles: GallerySearchSnapshot,
    speech: np.ndarray,
    native: list[_SpeechCandidate],
    previous: list[_SpeechCandidate],
    band: np.ndarray,
    limit: int,
) -> tuple[list[_SpeechCandidate], np.ndarray] | None:
    cohort = _Cohort(profiles)
    initial = len(native)
    mixture_level = float(np.linalg.norm(speech))
    residual = speech
    remaining = mixture_level
    sources: dict[str, np.ndarray] = {}
    tail = None
    while len(sources) < limit and remaining > 0.13 * mixture_level:
        if sources:
            native = rate_masks(engine, residual, band, alternate=False)
        alternate = rate_masks(engine, residual, band, alternate=True)
        chosen = _next_voice(engine, cohort, native, alternate, sources, mixture_level)
        if chosen is None:
            if len(sources) >= initial and (
                len(sources) == initial
                or engine.config.num_speakers > 0
                or remaining > 0.18 * mixture_level
            ):
                tail = _anonymous_tail(
                    engine, profiles, residual, native, alternate, mixture_level
                )
            break
        owner, estimate = chosen
        rest = residual - estimate
        level = float(np.linalg.norm(rest))
        if level >= 0.99 * remaining:
            break
        sources[owner] = estimate
        residual, remaining = rest, level
    count = len(sources) + int(tail is not None)
    if (
        count <= initial
        or (tail is None and remaining > 0.18 * mixture_level)
        or (engine.config.num_speakers > 0 and count != limit)
        or any(
            c.speaker_id is not None and c.speaker_id not in sources for c in previous
        )
    ):
        return None
    tracks = []
    residual = speech.copy()
    for estimate in sources.values():
        track = _analyze_local_track(
            engine, estimate, "sepformer:gallery_rate_recursive"
        )
        if track is None:
            return None
        tracks.append(track)
        residual -= track.audio
    owners: list[str | None] = list(sources)
    if tail is not None:
        views = engine._stem_identity_views(tail)
        if views is None:
            return None
        same = views @ l2_normalize(tail.embedding)
        rival = np.max(views @ _matrix(tracks, voice=True).T, axis=1)
        cfg = engine._engine_config
        if min(same) < cfg.match_threshold or min(same - rival) < cfg.match_margin:
            return None
        tracks.append(tail)
        owners.append(None)
        residual -= tail.audio
    engine._assign_known_identities(tracks, snapshot=profiles)
    if any(
        track.speaker_id != name for track, name in zip(tracks, owners, strict=True)
    ):
        return None
    rendered = _matrix(tracks, voice=False)
    for old in previous:
        if old.speaker_id is None:
            continue
        corr = np.abs((_matrix([old], voice=False) @ rendered.T)[0])
        best = int(np.argmax(corr))
        if (
            owners[best] != old.speaker_id
            and corr[best] >= np.sqrt(0.5)
            and corr[best] - corr[owners.index(old.speaker_id)]
            >= engine._identity_config.match_margin
        ):
            return None
    if np.linalg.norm(residual) > 0.18 * mixture_level or not _covers_existing(
        previous, tracks, engine.sample_rate
    ):
        return None
    return sorted(tracks, key=lambda c: c.start), residual
