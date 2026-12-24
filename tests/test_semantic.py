"""语义概率归类：语音、干扰、场景描述和合成声各归各的喵。"""

from __future__ import annotations

from bvr.semantic import classify_probabilities


def test_speech_and_music_are_both_reported_for_mixed_audio() -> None:
    """混音里语音和音乐要同时报出来；房间这种场景描述不算干扰。"""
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
    """动物和环境噪声都算干扰，概率取最高的那一个，事件按概率降序排。"""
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
    """室内外场景描述和静音都不算干扰，干扰概率应为 0、事件列表为空。"""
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
    """合成语音单独记在 synthetic 概率里，同时照常保留 Speech 事件。"""
    result = classify_probabilities({"Speech": 0.9, "Speech synthesizer": 0.62})
    assert result.synthetic_probability == 0.62
    assert result.speech_events[0].label == "Speech"
