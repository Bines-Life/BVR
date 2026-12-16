from __future__ import annotations

from bvr.soundscape import (
    SoundscapeFrame,
    family_scores,
    smooth_and_merge_frames,
)


def test_family_scores_separate_speech_music_animal_and_environment() -> None:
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
    scores = family_scores({"Bird vocalization, bird call, bird song": 0.95})
    assert scores["animal"] == 0.95
    assert scores["music"] == 0.0


def test_single_frame_flicker_is_smoothed_and_merged() -> None:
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
