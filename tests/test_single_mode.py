"""single 分轨输出模式与相关 CLI 参数的单元测试喵。"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

import bvr.cli.decompose as decompose_cli
import bvr.cli.transcribe as transcribe_cli
from bvr.cli import build_parser, main
from bvr.decomposer import DecompositionConfig
from bvr.decomposer.service import _select_single_tracks
from bvr.decomposer.types import _RenderedTrack
from bvr.timeline import RenderMode, TrackKind


def _rendered(kind: TrackKind) -> _RenderedTrack:
    """构造一条只带轨道类型的渲染结果，方便验证输出筛选喵。"""
    return _RenderedTrack(
        track_id=kind.value,
        kind=kind,
        label=kind.value,
        audio=np.zeros(1, dtype=np.float32),
        render_mode=RenderMode.SEPARATED_STEM,
        clips=(),
    )


def test_single_mode_validates_and_disables_unneeded_routes() -> None:
    """speech 模式自动关闭音乐与事件路线，vocal 保持完整路线供歌声提取喵。"""
    default = DecompositionConfig()
    assert default.single == "all"
    assert default.enable_music_separation is True
    assert default.enable_event_tracks is True

    speech = DecompositionConfig(single="speech")
    assert speech.single == "speech"
    assert speech.enable_music_separation is False
    assert speech.enable_event_tracks is False

    vocal = DecompositionConfig(single="vocal")
    assert vocal.single == "vocal"
    assert vocal.enable_music_separation is True
    assert vocal.enable_event_tracks is True

    with pytest.raises(ValueError, match="single"):
        DecompositionConfig(single="music")


def test_select_single_tracks_keeps_only_requested_kinds() -> None:
    """三种模式分别保留完整、speech+background 和 music.vocals 轨道喵。"""
    tracks = [
        _rendered(kind)
        for kind in (
            TrackKind.SPEECH,
            TrackKind.BACKGROUND,
            TrackKind.MUSIC,
            TrackKind.MUSIC_VOCALS,
            TrackKind.ANIMAL,
            TrackKind.ENVIRONMENT,
        )
    ]
    assert _select_single_tracks(tracks, "all") == tracks
    assert [track.kind for track in _select_single_tracks(tracks, "speech")] == [
        TrackKind.SPEECH,
        TrackKind.BACKGROUND,
    ]
    assert [track.kind for track in _select_single_tracks(tracks, "vocal")] == [
        TrackKind.MUSIC_VOCALS
    ]
    with pytest.raises(ValueError, match="single"):
        _select_single_tracks(tracks, "music")


def test_cli_exposes_no_itn_and_single_mode() -> None:
    """命令行默认开启 ITN、默认输出全部轨道，并支持显式关闭与切换模式喵。"""
    parser = build_parser()
    assert parser.parse_args(["transcribe", "a.wav"]).no_itn is False
    assert parser.parse_args(["transcribe", "a.wav", "--no-itn"]).no_itn is True
    assert parser.parse_args(["decompose", "a.wav", "--out", "p"]).single == "all"
    for mode in ("speech", "vocal", "all"):
        args = parser.parse_args(["decompose", "a.wav", "--out", "p", "--single", mode])
        assert args.single == mode
    with pytest.raises(SystemExit):
        parser.parse_args(["decompose", "a.wav", "--out", "p", "--single", "music"])


def test_transcribe_cli_passes_use_itn(monkeypatch, tmp_path) -> None:
    """`--no-itn` 会作为 `use_itn=False` 传给识别器喵。"""
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(1600, dtype=np.float32), 16000)
    captured: dict[str, object] = {}

    class FakeTranscriber:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def transcribe(self, source):
            return ()

    monkeypatch.setattr(transcribe_cli, "Transcriber", FakeTranscriber)
    assert main(["transcribe", str(wav), "--no-itn"]) == 0
    assert captured["use_itn"] is False
    assert main(["transcribe", str(wav)]) == 0
    assert captured["use_itn"] is True


def test_decompose_cli_passes_single_mode(monkeypatch, tmp_path) -> None:
    """`--single speech` 会进入分解配置并关闭音乐与事件路线喵。"""
    captured: dict[str, object] = {}

    class FakeProject:
        def to_dict(self):
            return {}

    class FakeDecomposer:
        def __init__(self, config, **kwargs):
            captured["config"] = config

        def decompose(self, audio, output):
            return FakeProject()

    monkeypatch.setattr(decompose_cli, "Decomposer", FakeDecomposer)
    assert (
        main(
            [
                "decompose",
                str(tmp_path / "a.wav"),
                "--out",
                str(tmp_path / "project"),
                "--single",
                "speech",
                "--json",
            ]
        )
        == 0
    )
    config = captured["config"]
    assert isinstance(config, DecompositionConfig)
    assert config.single == "speech"
    assert config.enable_music_separation is False
    assert config.enable_event_tracks is False
