"""声景家族打分与帧平滑合并的小用例喵。"""

from __future__ import annotations

from bvr.soundscape import (
    SoundscapeFrame,
    family_scores,
    smooth_and_merge_frames,
)


def test_family_scores_separate_speech_music_animal_and_environment() -> None:
    """五类标签各自映射到对应家族，得分原样带过来，不该多出别的家族。"""
    scores = family_scores(
        {
            "Speech": 0.91,
            "Music": 0.44,
            "Singing": 0.72,
            "Cat": 0.83,
            "Water": 0.61,
        }
    )
    assert scores == {
        "speech": 0.91,
        "singing": 0.72,
        "music": 0.44,
        "animal": 0.83,
        "environment": 0.61,
    }


def test_bird_song_is_animal_not_music() -> None:
    """鸟叫属于 animal 家族，别因为标签里带个 song 就错算成 music。"""
    scores = family_scores({"Bird vocalization, bird call, bird song": 0.95})
    assert scores["animal"] == 0.95
    assert scores["music"] == 0.0


def test_vocal_labels_are_singing_before_music_fallback() -> None:
    """吟唱、诵经和哼唱归到歌声家族，流式门控就不会把它们当纯音乐放行喵。"""
    for label in ("Chant", "Mantra", "Humming", "Song"):
        scores = family_scores({label: 0.8})
        assert scores["singing"] == 0.8
        assert scores["music"] == 0.0


def test_single_frame_flicker_is_smoothed_and_merged() -> None:
    """单帧抖动要被平滑掉：中间那帧 animal 太弱，应该被并进相邻的 music 区间。"""
    # 每个 `SoundscapeFrame` 依次是起始时间、结束时间、家族、置信度、语音概率。
    frames = [
        SoundscapeFrame(0, 1, "music", 0.8, 0.0),
        SoundscapeFrame(1, 2, "animal", 0.4, 0.0),
        SoundscapeFrame(2, 3, "music", 0.9, 0.0),
        SoundscapeFrame(3, 4, "animal", 0.7, 0.0),
    ]
    regions = smooth_and_merge_frames(frames)
    assert [(region.start, region.end, region.family) for region in regions] == [
        (0, 2, "music"),
        (2, 4, "animal"),
    ]
