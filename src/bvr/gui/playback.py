"""One output stream and one sample clock for all monitored tracks."""

from __future__ import annotations

from threading import Lock

import numpy as np
import sounddevice as sd

from ..timeline import TrackKind
from .session import Lane


class Monitor:
    def __init__(self) -> None:
        try:
            device = sd.query_devices(kind="output")
            self.rate = int(device["default_samplerate"])
            self.channels = min(2, int(device["max_output_channels"]))
        except sd.PortAudioError:
            # Opening and decomposing files also works without an output device.
            self.rate, self.channels = 48000, 2
        self.lanes: tuple[Lane, ...] = ()
        self.muted: set[int] = set()
        self.solo: int | None = 0  # None selects the output mix
        self.frame = 0
        self.active: frozenset[int] = frozenset()
        self._lock = Lock()
        self._stream: sd.OutputStream | None = None

    @property
    def length(self) -> int:
        return len(self.lanes[0].samples) if self.lanes else 0

    @property
    def playing(self) -> bool:
        return self._stream is not None and self._stream.active

    def load(self, lanes: tuple[Lane, ...], *, keep_input: bool = False) -> None:
        if not keep_input:
            self.pause()
        with self._lock:
            self.lanes = lanes
            # Parallel views overlap the residual and start muted in the output mix.
            parallel = {TrackKind.MUSIC, TrackKind.ANIMAL, TrackKind.ENVIRONMENT}
            has_residual = any(lane.kind == TrackKind.BACKGROUND for lane in lanes)
            muted = {
                i
                for i, lane in enumerate(lanes)
                if has_residual and lane.kind in parallel
            }
            if keep_input and 0 in self.muted:
                muted.add(0)
            self.muted = muted
            self.solo = 0
            self.frame = min(self.frame, self.length) if keep_input else 0
            self.active = frozenset()

    def mute(self, index: int, muted: bool) -> None:
        with self._lock:
            if muted:
                self.muted.add(index)
                self.active = self.active - {index}
            else:
                self.muted.discard(index)

    def seek(self, fraction: float) -> None:
        with self._lock:
            self.frame = round(np.clip(fraction, 0, 1) * self.length)
            self.active = frozenset()

    def play(self, solo: int | None) -> None:
        if not self.lanes or (solo is None and len(self.lanes) < 2):
            return
        if not self.playing or self.frame == self.length:
            self.pause()  # release a drained stream before replaying
        with self._lock:
            self.solo = solo
            if self.frame >= self.length:
                self.frame = 0
            self.active = frozenset()
        if self._stream is None:
            try:
                self._stream = sd.OutputStream(
                    samplerate=self.rate,
                    channels=self.channels,
                    dtype="float32",
                    blocksize=max(1, self.rate // 50),
                    latency="low",
                    callback=self._callback,
                )
                self._stream.start()
            except (sd.PortAudioError, ValueError):
                self.pause()
                raise

    def pause(self) -> None:
        if self._stream is not None:
            self._stream.abort()
            self._stream.close()
            self._stream = None
        self.active = frozenset()

    def _callback(self, output, frames, timing, status) -> None:
        if self.render(output):
            raise sd.CallbackStop

    def render(self, output: np.ndarray) -> bool:
        """Fill a device block. Return True once the final samples are queued."""
        output.fill(0)
        with self._lock:
            end = min(self.frame + len(output), self.length)
            count = end - self.frame
            active = set()
            indices = range(1, len(self.lanes)) if self.solo is None else (self.solo,)
            for index in indices:
                if index in self.muted or not count:
                    continue
                block = self.lanes[index].samples[self.frame : end]
                if output.shape[1] == 1 and block.shape[1] > 1:
                    block = block.mean(axis=1, keepdims=True)
                output[:count] += block
                if np.mean(np.square(block)) > 10 ** (-55 / 10):
                    active.add(index)
            np.clip(output[:count], -1, 1, out=output[:count])
            self.active = frozenset(active)
            self.frame = end
            return end == self.length
