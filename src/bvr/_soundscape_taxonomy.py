"""AudioSet label taxonomy for soundscape families."""

from __future__ import annotations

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
