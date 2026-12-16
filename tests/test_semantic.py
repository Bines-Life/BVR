from __future__ import annotations

from bvr.semantic import classify_probabilities


def test_speech_and_music_are_both_reported_for_mixed_audio() -> None:
    result = classify_probabilities(
        {
            "Speech": 0.88,
            "Music": 0.42,
            "Inside, small room": 0.95,
            "Silence": 0.2,
        }
    )
    assert result.speech_probability == 0.88
    assert result.interference_probability == 0.42
    assert result.interference_events[0].label == "Music"


def test_animal_and_environmental_sounds_are_interference() -> None:
    result = classify_probabilities(
        {"Speech": 0.02, "Animal": 0.94, "Cat": 0.92, "Environmental noise": 0.4}
    )
    assert result.speech_probability == 0.02
    assert result.interference_probability == 0.94
    assert [event.label for event in result.interference_events[:2]] == [
        "Animal",
        "Cat",
    ]


def test_scene_descriptions_and_silence_are_not_interference() -> None:
    result = classify_probabilities(
        {
            "Speech": 0.99,
            "Inside, large room or hall": 0.9,
            "Outside, urban or manmade": 0.7,
            "Silence": 0.5,
        }
    )
    assert result.interference_probability == 0.0
    assert result.interference_events == ()


def test_synthetic_speech_is_tracked_separately() -> None:
    result = classify_probabilities({"Speech": 0.9, "Speech synthesizer": 0.62})
    assert result.synthetic_probability == 0.62
    assert result.speech_events[0].label == "Speech"
