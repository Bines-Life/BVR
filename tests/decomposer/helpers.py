from __future__ import annotations

import numpy as np

from bvr.errors import BvrError
from bvr.soundscape import SoundscapeFrame


class _FrequencyEmbedder:
    """Map a 220 Hz tone to speaker A and a 440 Hz tone to speaker B."""

    def __init__(self) -> None:
        self.sample_rate = 16000

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float64)
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        peak = float(frequencies[int(np.argmax(spectrum))])
        if peak < 330.0:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


def _tone(frequency: float, amplitude: float, seconds: float) -> np.ndarray:
    time = np.arange(round(seconds * 16000), dtype=np.float64) / 16000.0
    return (amplitude * np.cos(2 * np.pi * frequency * time)).astype(np.float32)


class _ThreeBandEmbedder:
    """Map 220/440/660 Hz test tones to three orthogonal speakers."""

    def __init__(self) -> None:
        self.max_accompaniment_ratio = 0.0
        self.min_accompaniment_ratio = float("inf")

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float64)
        if len(audio) == 0 or float(np.mean(audio**2)) < 1e-10:
            raise BvrError("静音无法提取声纹")
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        frequencies = np.fft.rfftfreq(len(audio), d=1.0 / sample_rate)
        accompaniment_index = int(np.argmin(np.abs(frequencies - 110.0)))
        self.max_accompaniment_ratio = max(
            self.max_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        self.min_accompaniment_ratio = min(
            self.min_accompaniment_ratio,
            float(spectrum[accompaniment_index] / max(1e-12, np.max(spectrum))),
        )
        peak = float(frequencies[int(np.argmax(spectrum))])
        if peak < 300.0:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if peak < 500.0:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _music_frames(duration: float = 8.0) -> list[SoundscapeFrame]:
    frames: list[SoundscapeFrame] = []
    speech_ranges = ((0.0, 1.1), (1.5, 2.2), (2.8, 3.7), (6.9, 7.5))
    song_range = (4.5, 6.5)
    for index in range(round(duration / 0.25)):
        start = index * 0.25
        end = start + 0.25
        center = (start + end) / 2.0
        speech = any(left <= center <= right for left, right in speech_ranges)
        song = song_range[0] <= center <= song_range[1]
        frames.append(
            SoundscapeFrame(
                start=start,
                end=end,
                family="singing" if song else "music",
                confidence=0.95,
                speech_probability=0.95 if speech else 0.05,
                events=(("Speech" if speech else "Music", 0.95),),
                scores=(
                    ("music", 0.95),
                    ("singing", 0.95 if song else 0.01),
                ),
            )
        )
    return frames
