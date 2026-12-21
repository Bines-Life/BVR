"""Splice verified local speech and music images while preserving the mixture."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .music_overlap_evidence import MUSIC_PAIR_ORIGIN, MusicPair
from .music_overlap_tracks import spliced_clips
from .types import _SpeechCandidate


class MusicEdits:
    def __init__(
        self,
        tracks: list[_SpeechCandidate],
        residual: np.ndarray,
        bed: np.ndarray,
        rate: int,
    ):
        self.tracks = list(tracks)
        self.residual = residual
        self.bed = bed
        self.rate = rate
        self.anchors: dict[int, np.ndarray] = {}
        self._owned: set[int] = set()
        self._edge: dict[int, np.ndarray] = {}
        self._end = -1

    def apply(
        self, pair: MusicPair, order: tuple[int, int], lo: int, hi: int, start: int
    ) -> None:
        if not self._owned:
            self.residual = self.residual.copy()
            self.bed = self.bed.copy()
        fade = min(round(0.020 * self.rate), (hi - lo) // 2)
        sources = {idx: c.audio for idx, c in zip(order, pair.speakers, strict=True)}
        sources[-1] = pair.accompaniment
        # At adjacent accepted blocks, blend the estimates across the boundary,
        # in the same speaker order. Fading back to the old (mixed) guide here
        # would reintroduce a short burst of crosstalk on every window edge.
        join = (
            fade > 0
            and self._end == lo
            and lo - start >= fade
            and self._edge.keys() == sources.keys()
            and all(len(a) == 2 * fade for a in self._edge.values())
        )
        first = lo - fade if join else lo
        weight = np.ones(hi - first, dtype=np.float32)
        ramp = np.sin(np.linspace(0, np.pi / 2, fade, dtype=np.float32)) ** 2
        if first > 0 and fade and not join:
            weight[:fade] = ramp
        if hi < len(self.bed) and fade:
            weight[-fade:] = ramp[::-1]
        for idx, c in zip(order, pair.speakers, strict=True):
            if idx == len(self.tracks):
                self.tracks.append(
                    replace(c, audio=np.zeros_like(self.bed), clips=(), cluster_id=None)
                )
            elif idx not in self._owned:
                self.tracks[idx] = replace(
                    self.tracks[idx], audio=self.tracks[idx].audio.copy()
                )
            self._owned.add(idx)
            old = self.tracks[idx]
            clips = spliced_clips(
                old.clips,
                c.clips,
                lo / self.rate,
                hi / self.rate,
                start / self.rate,
                fade / self.rate if lo > 0 else 0.0,
                fade / self.rate if hi < len(self.bed) else 0.0,
            )
            self.tracks[idx] = replace(
                old,
                clips=clips,
                origins=tuple(
                    dict.fromkeys(
                        (*old.origins, "spleeter:music_first_vocals", MUSIC_PAIR_ORIGIN)
                    )
                ),
                speaker_id=old.speaker_id or c.speaker_id,
                display_name=old.display_name or c.display_name,
                identity_score=c.identity_score if c.speaker_id else old.identity_score,
            )
            self.anchors[idx] = c.embedding
        blend = (
            np.sin(np.linspace(0, np.pi / 2, 2 * fade, dtype=np.float32)) ** 2
            if join
            else None
        )
        for idx, source in sources.items():
            values = source[first - start : hi - start]
            if blend is not None:
                values = values.copy()
                values[: 2 * fade] = (
                    self._edge[idx] * (1 - blend) + values[: 2 * fade] * blend
                )
            dest = (self.bed if idx == -1 else self.tracks[idx].audio)[first:hi]
            delta = weight * (values - dest)
            dest += delta
            if idx != -1:
                self.residual[first:hi] -= delta
        edge = hi - start
        self._edge = (
            {idx: src[edge - fade : edge + fade].copy() for idx, src in sources.items()}
            if fade and edge + fade <= len(pair.accompaniment)
            else {}
        )
        self._end = hi
