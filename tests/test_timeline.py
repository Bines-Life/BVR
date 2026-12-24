"""时间线数据结构：区间合并规则，以及枚举、元组和 clip 的序列化喵。"""

from __future__ import annotations

import json

from bvr.timeline import (
    RenderMode,
    TimelineClip,
    TimelineProject,
    Track,
    TrackKind,
    merge_intervals,
)


def test_merge_intervals_handles_gaps_and_minimum_duration() -> None:
    """小于等于 max_gap 的空隙要合并，太短的碎片直接丢掉，乱序输入也得先排好。"""
    merged = merge_intervals(
        [(3.0, 4.0), (0.0, 0.4), (0.5, 1.0), (1.1, 1.2)],
        max_gap_seconds=0.1,
        min_duration_seconds=0.5,
    )
    assert merged == [(0.0, 1.2), (3.0, 4.0)]


def test_timeline_project_serializes_enums_tuples_and_clips() -> None:
    """导出字典时枚举要变成字符串值，元组要变成列表，clip 里的字段一个不落。"""
    clip = TimelineClip(0, 1000, labels=("speech",), confidence=0.9)
    # 构造一条最小可用的 speech 轨：48 kHz 单声道、1 秒、独立干声渲染。
    track = Track(
        track_id="speech.speaker_01",
        kind=TrackKind.SPEECH,
        label="Speaker 01",
        file="tracks/speech.speaker_01.wav",
        sample_rate=48000,
        channels=1,
        duration_ms=1000,
        render_mode=RenderMode.SEPARATED_STEM,
        clips=(clip,),
    )
    project = TimelineProject(duration_ms=1000, tracks=(track,))
    payload = project.to_dict()
    encoded = json.dumps(payload)
    # 枚举取 value、元组转列表，整体还得能直接 json.dumps。
    assert payload["tracks"][0]["kind"] == "speech"
    assert payload["tracks"][0]["render_mode"] == "separated_stem"
    assert payload["tracks"][0]["clips"][0]["labels"] == ["speech"]
    assert "speech.speaker_01" in encoded
