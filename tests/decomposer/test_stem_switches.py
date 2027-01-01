"""独立控制音乐分离及事件输出，覆盖真实工程写盘、标签证据与模型失败。"""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bvr.cli import main
from bvr.decomposer import Decomposer, DecompositionConfig, service
from bvr.decomposer.types import _SpeechCandidate
from bvr.errors import ModelError
from bvr.soundscape import SoundscapeAnalyzer, SoundscapeFrame
from bvr.timeline import RenderMode, TrackKind

from .helpers import _tone


def _engine(
    monkeypatch, *, single="all", music=True, events=True, cinematic=False, requested=1
):
    cfg = DecompositionConfig(
        single=single,
        enable_music_separation=music,
        enable_event_tracks=events,
        cinematic_vocals=cinematic,
        enable_diarization=False,
        enable_target_extraction=False,
        enable_blind_speaker_separation=False,
        enable_background_reduction=False,
        identity_review="off",
        auto_download=False,
        num_speakers=requested,
        fade_ms=0,
    )

    def models(root, **kwargs):
        assert not kwargs["download"]
        assert kwargs["include_music_separation"] == cfg.enable_music_separation
        assert kwargs["include_semantic"] == (
            cfg.enable_music_separation or cfg.enable_event_tracks
        )
        assert kwargs["include_cinematic"] == (
            cfg.enable_music_separation and (cinematic or single == "remix")
        )
        return SimpleNamespace(
            silero_vad="vad",
            audio_tagger_model="tagger",
            audio_tagger_labels="labels",
            spleeter_vocals="vocals",
            spleeter_accompaniment="accompaniment",
        )

    def conventional(x):
        candidate = _SpeechCandidate(
            0.2 * x, ((0.0, 3.0, 0.9),), np.ones(2), 0.9, ("diarization",)
        )
        return [candidate], x - candidate.audio, []

    monkeypatch.setattr(
        service, "find_spec", lambda name: object() if single == "remix" else None
    )
    monkeypatch.setattr(service, "ensure_models", models)
    monkeypatch.setattr(
        service,
        "load_speaker_embedder",
        lambda paths, config: (SimpleNamespace(model_id="fake"), "hash"),
    )
    monkeypatch.setattr(service, "SileroSegmenter", lambda *args: object())
    monkeypatch.setattr(service, "SemanticAssessor", lambda *args: object())
    monkeypatch.setattr(service, "SpleeterSeparator", lambda *args, **kwargs: object())
    engine = Decomposer(cfg)
    assert (engine._music is not None) == cfg.enable_music_separation
    assert (
        engine._semantic is not None
    ) == engine._engine_config.enable_semantic_filter
    assert (engine._semantic is not None) == (
        cfg.enable_music_separation or cfg.enable_event_tracks
    )
    engine._extract_conventional_speech_tracks = conventional
    engine._remix_music_head = lambda samples: samples
    return engine


def _render(monkeypatch, out, engine, *, fail_at=(), family="singing", confidence=0.45):
    calls = []

    def separate(samples, rate):
        calls.append(samples)
        if len(calls) in fail_at:
            raise ModelError("failed")
        return samples * 0.25, samples * 0.75

    if engine._music is not None:
        engine._music = SimpleNamespace(separate=separate)
    # 默认唱歌帧能触发背景分离，但达不到整段音乐优先路线的 0.50 门槛。
    frames = [
        SoundscapeFrame(i, i + 1, label, confidence, 0, scores=((label, confidence),))
        for i, label in enumerate((family, "animal", "environment"))
    ]
    monkeypatch.setattr(SoundscapeAnalyzer, "frames", lambda *args: frames)
    source = _tone(220.0, 0.1, 3.0)
    project = engine.decompose((source, 16000), out)
    tracks = {t.kind: t for t in project.tracks}
    assert len(tracks) == len(project.tracks)
    assert {out / t.file for t in project.tracks} == set(out.rglob("*.wav"))
    waves = {
        kind: sf.read(out / track.file, dtype="float32")[0]
        for kind, track in tracks.items()
    }
    np.testing.assert_allclose(waves[TrackKind.MASTER], source, atol=2e-7)
    if engine.config.single != "vocal":
        foreground = waves[TrackKind.SPEECH] + waves.get(TrackKind.MUSIC_VOCALS, 0)
        if engine.config.single == "remix":
            foreground += waves.get(TrackKind.MUSIC, 0)
        np.testing.assert_allclose(waves[TrackKind.SPEECH], source * 0.2, atol=2e-7)
        np.testing.assert_allclose(
            foreground + waves[TrackKind.BACKGROUND], source, atol=5e-7
        )
    for kind in (TrackKind.MUSIC, TrackKind.MUSIC_VOCALS):
        if kind in tracks:
            assert tracks[kind].render_mode is RenderMode.SEPARATED_STEM
            assert "spleeter" in tracks[kind].models
    if TrackKind.MUSIC_VOCALS in waves:
        np.testing.assert_allclose(
            waves[TrackKind.MUSIC_VOCALS][:16000], source[:16000] * 0.2, atol=2e-7
        )
        assert not waves[TrackKind.MUSIC_VOCALS][16000:].any()
    if TrackKind.ANIMAL in waves:
        np.testing.assert_allclose(
            waves[TrackKind.ANIMAL][16000:32000], source[16000:32000] * 0.8, atol=2e-7
        )
    return tracks, project.warnings, len(calls)


@pytest.mark.parametrize("single", ["all", "speech", "remix", "vocal"])
def test_requested_speakers_count_exported_dialogue_only(monkeypatch, tmp_path, single):
    engine = _engine(monkeypatch, single=single, requested=np.int32(2))
    tracks, warnings, _ = _render(monkeypatch, tmp_path, engine)
    data = json.loads((tmp_path / "timeline.json").read_text("utf-8"))
    assert data["metadata"]["requested_num_speakers"] == 2
    assert data["metadata"]["speakers_extracted"] == 1
    assert (TrackKind.SPEECH in tracks) == (single != "vocal")
    expected = () if single == "vocal" else ("speech_track_count_differs_from_request",)
    assert warnings == expected and data["warnings"] == list(expected)


@pytest.mark.parametrize("requested", [1, 2])
def test_count_tracks_even_if_they_share_an_identity(monkeypatch, tmp_path, requested):
    engine = _engine(monkeypatch, single="speech", requested=requested)
    extract = engine._extract_conventional_speech_tracks

    def split(x):
        (speech,), _, _ = extract(x)
        duplicate = replace(speech, speaker_id="same")
        return [duplicate, replace(duplicate)], x - 2 * speech.audio, ["existing"]

    engine._extract_conventional_speech_tracks = split
    x = _tone(220, 0.1, 3)
    project = engine.decompose((np.column_stack([x, -x]), 16000), tmp_path)
    assert [t.speaker_id for t in project.tracks if t.kind == TrackKind.SPEECH] == [
        "same",
        "same",
    ]
    expected = ["existing", "inverted_stereo_using_left_channel"]
    if requested == 1:
        expected.append("speech_track_count_differs_from_request")
    assert project.warnings == tuple(expected)


def test_cli_silence_distinguishes_request_from_limit(monkeypatch, tmp_path, capsys):
    _engine(monkeypatch, single="speech")
    monkeypatch.setattr(
        Decomposer, "_extract_speech_tracks", lambda self, x: ([], x, [])
    )
    audio = tmp_path / "silence.wav"
    sf.write(audio, np.zeros(16000), 16000)
    out = tmp_path / "project"
    args = [
        "decompose",
        str(audio),
        "--out",
        str(out),
        "--single",
        "speech",
        "--offline",
        "--no-diarization",
        "--no-target-extraction",
        "--no-blind-separation",
        "--max-speakers",
        "2",
        "--overwrite",
    ]
    warning = "speech_track_count_differs_from_request"
    explicit = [*args, "--num-speakers", "2"]
    assert main(explicit) == 0
    assert capsys.readouterr().out.count(warning) == 1
    assert main([*explicit, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["warnings"] == [warning]
    assert result["metadata"]["requested_num_speakers"] == 2
    assert result["metadata"]["speakers_extracted"] == 0
    assert main([*args, "--json"]) == 0
    auto = json.loads(capsys.readouterr().out)
    assert auto == json.loads((out / "timeline.json").read_text("utf-8"))
    assert auto["metadata"]["speaker_count_estimated"]
    assert "requested_num_speakers" not in auto["metadata"]
    assert warning not in auto["warnings"]


@pytest.mark.parametrize("music", [False, True])
@pytest.mark.parametrize("events", [False, True])
def test_all_respects_music_and_event_switches(monkeypatch, tmp_path, music, events):
    engine = _engine(monkeypatch, music=music, events=events)
    tracks, warnings, calls = _render(monkeypatch, tmp_path, engine)
    expected = {TrackKind.MASTER, TrackKind.SPEECH, TrackKind.BACKGROUND}
    if music:
        expected.update((TrackKind.MUSIC, TrackKind.MUSIC_VOCALS))
    if events:
        expected.update((TrackKind.ANIMAL, TrackKind.ENVIRONMENT))
    assert set(tracks) == expected
    assert not warnings
    assert calls == (2 if music else 0)
    assert [c.labels[0] for c in tracks[TrackKind.BACKGROUND].clips] == (
        ["singing", "animal", "environment"] if music or events else ["background"]
    )


@pytest.mark.parametrize("events", [False, True])
def test_vocal_only_uses_residual_and_requires_singing(monkeypatch, tmp_path, events):
    engine = _engine(monkeypatch, single="vocal", events=events)
    tracks, warnings, calls = _render(monkeypatch, tmp_path / "song", engine)
    assert set(tracks) == {TrackKind.MASTER, TrackKind.MUSIC_VOCALS}
    assert not warnings and calls == 1
    tracks, warnings, calls = _render(
        monkeypatch, tmp_path / "instrumental", engine, family="music"
    )
    assert set(tracks) == {TrackKind.MASTER}
    assert not warnings and calls == 0


def test_speech_disables_optional_music_models(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, single="speech", cinematic=True)
    tracks, warnings, calls = _render(monkeypatch, tmp_path, engine)
    assert set(tracks) == {TrackKind.MASTER, TrackKind.SPEECH, TrackKind.BACKGROUND}
    assert not warnings and calls == 0


@pytest.mark.parametrize("single", ["all", "speech", "vocal", "remix"])
def test_opposite_stereo_keeps_master_and_uses_mono_route(
    monkeypatch, tmp_path, single
):
    engine = _engine(monkeypatch, single=single)
    if engine._music is not None:
        engine._music = SimpleNamespace(separate=lambda x, _: (0.25 * x, 0.75 * x))
    frames = [SoundscapeFrame(0, 1, "singing", 0.45, 0, scores=(("singing", 0.45),))]
    monkeypatch.setattr(SoundscapeAnalyzer, "frames", lambda *args: frames)
    rate = 44100
    x = (0.17 * np.sin(np.arange(3 * rate) * (2 * np.pi * 275 / rate))).astype(
        "float32"
    )
    original = np.column_stack([x, -x])
    project = engine.decompose((original, rate), tmp_path / "pair")
    mono = engine.decompose((x, rate), tmp_path / "mono")
    assert project.channels == project.tracks[0].channels == 2
    assert project.tracks[0].rms_dbfs == pytest.approx(mono.tracks[0].rms_dbfs)
    assert project.metadata["analysis_downmix"] == "mono_master_left"
    assert "inverted_stereo_using_left_channel" in project.warnings
    assert "analysis_downmix" not in mono.metadata
    assert "inverted_stereo_using_left_channel" not in mono.warnings
    if single == "remix":
        assert project.metadata["remix_target"] == "mono_master_left"
        assert mono.metadata["remix_target"] == "mono_master_channel_mean"
    master = tmp_path / "pair" / "master.wav"
    assert sf.info(master).subtype == "FLOAT"
    assert sf.info(tmp_path / "mono" / "master.wav").subtype == "PCM_24"
    np.testing.assert_array_equal(sf.read(master)[0], original)
    np.testing.assert_array_equal(
        service.load_audio_pair(master)[1].samples,
        service.load_audio_pair((x, rate))[1].samples,
    )
    assert [t.track_id for t in project.tracks] == [t.track_id for t in mono.tracks]
    total = np.zeros(len(x))
    for track in project.tracks[1:]:
        samples = sf.read(tmp_path / "pair" / track.file)[0]
        np.testing.assert_array_equal(
            samples, sf.read(tmp_path / "mono" / track.file)[0]
        )
        if single == "remix" or track.kind in (
            TrackKind.SPEECH,
            TrackKind.MUSIC_VOCALS,
            TrackKind.BACKGROUND,
        ):
            total += samples
    if single != "vocal":
        np.testing.assert_allclose(total, x, atol=5e-7)


def test_instrumental_needs_no_residual_vocal_inference(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, events=False)
    tracks, warnings, calls = _render(monkeypatch, tmp_path, engine, family="music")
    assert set(tracks) == {
        TrackKind.MASTER,
        TrackKind.SPEECH,
        TrackKind.BACKGROUND,
        TrackKind.MUSIC,
    }
    assert not warnings and calls == 1


def test_remix_preserves_additive_stems_without_event_views(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, single="remix")
    tracks, warnings, calls = _render(monkeypatch, tmp_path, engine)
    assert set(tracks) == {
        TrackKind.MASTER,
        TrackKind.SPEECH,
        TrackKind.BACKGROUND,
        TrackKind.MUSIC,
        TrackKind.MUSIC_VOCALS,
    }
    assert not warnings and calls == 2
    with pytest.raises(ValueError, match="remix"):
        DecompositionConfig(single="remix", enable_event_tracks=False)


@pytest.mark.parametrize("single", ["all", "remix"])
@pytest.mark.parametrize("fail_at", [1, 2])
def test_failed_separation_never_exports_copies_of_the_residual(
    monkeypatch, tmp_path, single, fail_at
):
    engine = _engine(monkeypatch, single=single)
    tracks, warnings, calls = _render(monkeypatch, tmp_path, engine, fail_at=(fail_at,))
    expected = {TrackKind.MASTER, TrackKind.SPEECH, TrackKind.BACKGROUND}
    if single == "all":
        expected.update((TrackKind.ANIMAL, TrackKind.ENVIRONMENT))
    assert set(tracks) == expected
    assert warnings == ("music_separation_failed:ModelError",)
    assert calls == fail_at


def test_music_first_failure_falls_back_and_warning_is_per_job(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, events=False)
    tracks, warnings, calls = _render(
        monkeypatch, tmp_path / "first", engine, fail_at=(1,), confidence=0.85
    )
    assert TrackKind.MUSIC_VOCALS in tracks
    assert warnings == ("music_first_separation_failed:ModelError",)
    assert calls == 3
    tracks, warnings, calls = _render(
        monkeypatch, tmp_path / "second", engine, family="unknown"
    )
    assert TrackKind.MUSIC_VOCALS not in tracks and TrackKind.MUSIC not in tracks
    assert not warnings and calls == 0


def test_vocal_failed_on_both_routes_preserves_only_master(monkeypatch, tmp_path):
    engine = _engine(monkeypatch, single="vocal", events=False)
    tracks, warnings, calls = _render(
        monkeypatch, tmp_path, engine, fail_at=(1, 2), confidence=0.85
    )
    assert set(tracks) == {TrackKind.MASTER}
    assert warnings == (
        "music_first_separation_failed:ModelError",
        "music_separation_failed:ModelError",
    )
    assert calls == 2


def test_vocal_without_music_fails_before_model_loading(monkeypatch, capsys):
    monkeypatch.setattr(
        service,
        "ensure_models",
        lambda *args, **kwargs: pytest.fail("unexpected model load"),
    )
    with pytest.raises(ValueError, match="vocal"):
        DecompositionConfig(single="vocal", enable_music_separation=False)
    assert (
        main(
            [
                "decompose",
                "unused.wav",
                "--out",
                "unused",
                "--single",
                "vocal",
                "--no-music",
            ]
        )
        == 1
    )
    assert "--no-music" in capsys.readouterr().err
