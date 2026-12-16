"""Windowed sound-event families used to label background tracks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .semantic import SemanticAssessor


@dataclass(frozen=True)
class SoundscapeFrame:
    start: float
    end: float
    family: str
    confidence: float
    speech_probability: float
    events: tuple[tuple[str, float], ...] = ()
    scores: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class EventRegion:
    start: float
    end: float
    family: str
    confidence: float
    events: tuple[tuple[str, float], ...] = ()

    @property
    def duration(self) -> float:
        return self.end - self.start


_SINGING_LABELS = {
    "singing",
    "male singing",
    "female singing",
    "child singing",
    "synthetic singing",
    "choir",
    "rapping",
    "a capella",
    "vocal music",
}

_MUSIC_LABELS = {
    "music",
    "musical instrument",
    "song",
    "pop music",
    "hip hop music",
    "rock music",
    "background music",
    "theme music",
    "soundtrack music",
    "classical music",
    "electronic music",
    "folk music",
    "jazz",
    "guitar",
    "electric guitar",
    "bass guitar",
    "acoustic guitar",
    "piano",
    "electric piano",
    "keyboard (musical)",
    "organ",
    "drum kit",
    "drum machine",
    "drum",
    "snare drum",
    "bass drum",
    "violin, fiddle",
    "cello",
    "double bass",
    "flute",
    "saxophone",
    "trumpet",
    "harp",
    "percussion",
    "mallet percussion",
    "vibraphone",
    "harpsichord",
    "brass instrument",
    "bowed string instrument",
    "wind instrument, woodwind instrument",
    "plucked string instrument",
}

_ANIMAL_LABELS = {
    "animal",
    "domestic animals, pets",
    "livestock, farm animals, working animals",
    "wild animals",
    "dog",
    "bark",
    "bow-wow",
    "yip",
    "howl",
    "growling",
    "whimper (dog)",
    "canidae, dogs, wolves",
    "cat",
    "meow",
    "caterwaul",
    "purr",
    "horse",
    "cattle, bovinae",
    "pig",
    "oink",
    "goat",
    "sheep",
    "chicken, rooster",
    "duck",
    "goose",
    "roaring cats (lions, tigers)",
    "roar",
    "bird",
    "bird vocalization, bird call, bird song",
    "pigeon, dove",
    "bird flight, flapping wings",
    "rodents, rats, mice",
    "mouse",
    "insect",
    "cricket",
    "bee, wasp, etc.",
    "frog",
    "snake",
}

_ENVIRONMENT_LABELS = {
    "wind",
    "wind noise (microphone)",
    "thunderstorm",
    "thunder",
    "water",
    "rain",
    "raindrop",
    "rain on surface",
    "waterfall",
    "stream",
    "gurgling",
    "trickle, dribble",
    "pour",
    "fire",
    "crackle",
    "vehicle",
    "motor vehicle (road)",
    "car",
    "car passing by",
    "truck",
    "motorcycle",
    "train",
    "aircraft",
    "aircraft engine",
    "jet engine",
    "helicopter",
    "boat, water vehicle",
    "engine",
    "traffic noise, roadway noise",
    "vehicle horn, car horn, honking",
    "siren",
    "civil defense siren",
    "police car (siren)",
    "ambulance (siren)",
    "fire engine, fire truck (siren)",
    "alarm",
    "alarm clock",
    "car alarm",
    "fire alarm",
    "smoke detector, smoke alarm",
    "buzzer",
    "beep, bleep",
    "reversing beeps",
    "bell",
    "church bell",
    "doorbell",
    "door",
    "sliding door",
    "knock",
    "glass",
    "explosion",
    "gunshot, gunfire",
    "fireworks",
    "firecracker",
    "sewing machine",
    "noise",
    "environmental noise",
    "white noise",
    "pink noise",
    "hubbub, speech noise, speech babble",
    "sound effect",
}

_FAMILY_KEYWORDS = {
    "animal": (
        "animal",
        "dog",
        "bark",
        "cat",
        "meow",
        "bird",
        "horse",
        "cattle",
        "pig",
        "goat",
        "sheep",
        "chicken",
        "rooster",
        "duck",
        "goose",
        "insect",
        "frog",
        "snake",
        "rodent",
        "mouse",
        "howl",
        "growl",
        "roar",
    ),
    "singing": ("singing", "choir", "rapping", "a capella", "vocal music"),
    "music": (
        "music",
        "instrument",
        "guitar",
        "piano",
        "drum",
        "violin",
        "cello",
        "flute",
        "saxophone",
        "trumpet",
        "harp",
        "percussion",
        "jazz",
        "song",
    ),
    "environment": (
        "noise",
        "water",
        "rain",
        "wind",
        "thunder",
        "storm",
        "fire",
        "vehicle",
        "traffic",
        "engine",
        "siren",
        "alarm",
        "bell",
        "door",
        "glass",
        "explosion",
        "gunshot",
        "train",
        "aircraft",
        "boat",
        "machine",
    ),
}


def _family_for_label(label: str) -> str | None:
    key = label.casefold().strip()
    if key == "singing bowl":
        return None
    if key in _SINGING_LABELS:
        return "singing"
    if key in _ANIMAL_LABELS:
        return "animal"
    if key in _MUSIC_LABELS:
        return "music"
    if key in _ENVIRONMENT_LABELS:
        return "environment"
    for family in ("singing", "animal", "music", "environment"):
        if any(keyword in key for keyword in _FAMILY_KEYWORDS[family]):
            return family
    return None


def family_scores(probabilities: dict[str, float]) -> dict[str, float]:
    scores = {
        "speech": 0.0,
        "singing": 0.0,
        "music": 0.0,
        "animal": 0.0,
        "environment": 0.0,
    }
    speech_labels = {
        "speech",
        "male speech, man speaking",
        "female speech, woman speaking",
        "child speech, kid speaking",
        "conversation",
        "narration, monologue",
        "whispering",
        "speech synthesizer",
    }
    for label, probability in probabilities.items():
        key = label.casefold().strip()
        if key in speech_labels:
            scores["speech"] = max(scores["speech"], float(probability))
            continue
        family = _family_for_label(label)
        if family is not None:
            scores[family] = max(scores[family], float(probability))
    return scores


class SoundscapeAnalyzer:
    """Classify background audio into time-indexed music/animal/environment frames."""

    def __init__(
        self,
        assessor: SemanticAssessor,
        *,
        window_seconds: float = 2.0,
        hop_seconds: float = 1.0,
        confidence_threshold: float = 0.30,
    ):
        if window_seconds <= 0 or hop_seconds <= 0:
            raise ValueError("soundscape window and hop must be positive")
        self.assessor = assessor
        self.window_seconds = float(window_seconds)
        self.hop_seconds = float(hop_seconds)
        self.confidence_threshold = float(confidence_threshold)

    def frames(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> list[SoundscapeFrame]:
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        duration = len(audio) / float(sample_rate)
        if duration <= 0:
            return []
        frame_count = max(1, math.ceil(duration / self.hop_seconds))
        result: list[SoundscapeFrame] = []
        for index in range(frame_count):
            start = index * self.hop_seconds
            end = min(duration, start + self.hop_seconds)
            center = (start + end) / 2.0
            window_start = max(0.0, center - self.window_seconds / 2.0)
            window_end = min(duration, window_start + self.window_seconds)
            window_start = max(0.0, window_end - self.window_seconds)
            first = round(window_start * sample_rate)
            last = round(window_end * sample_rate)
            window = audio[first:last]
            target = round(self.window_seconds * sample_rate)
            if len(window) < target:
                window = np.pad(window, (0, target - len(window)))
            probabilities = self.assessor.probabilities(window, sample_rate)
            scores = family_scores(probabilities)
            speech = scores.pop("speech")
            family, confidence = max(scores.items(), key=lambda item: item[1])
            if confidence < self.confidence_threshold:
                family = "unknown"
            ranked_events = tuple(
                sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[
                    :5
                ]
            )
            result.append(
                SoundscapeFrame(
                    start=start,
                    end=end,
                    family=family,
                    confidence=float(confidence),
                    speech_probability=float(speech),
                    events=ranked_events,
                    scores=tuple(scores.items()),
                )
            )
        return result


def smooth_and_merge_frames(frames: list[SoundscapeFrame]) -> list[EventRegion]:
    if not frames:
        return []
    labels = [frame.family for frame in frames]
    smoothed = list(labels)
    for index in range(1, len(labels) - 1):
        if labels[index - 1] == labels[index + 1] != labels[index]:
            smoothed[index] = labels[index - 1]
    regions: list[EventRegion] = []
    start_index = 0
    for index in range(1, len(frames) + 1):
        boundary = index == len(frames) or smoothed[index] != smoothed[start_index]
        if not boundary:
            continue
        family = smoothed[start_index]
        chunk = frames[start_index:index]
        confidence = sum(frame.confidence for frame in chunk) / len(chunk)
        events: dict[str, float] = {}
        for frame in chunk:
            for label, probability in frame.events:
                events[label] = max(events.get(label, 0.0), probability)
        regions.append(
            EventRegion(
                start=frames[start_index].start,
                end=frames[index - 1].end,
                family=family,
                confidence=float(confidence),
                events=tuple(
                    sorted(events.items(), key=lambda item: item[1], reverse=True)[:5]
                ),
            )
        )
        start_index = index
    return regions
