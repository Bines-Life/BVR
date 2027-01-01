"""配乐下的漏录提示只依赖同一处未认领的对白证据。"""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.music_gap_warning import MusicGapAnalyzer, missed_dialogue
from bvr.decomposer.types import _MusicFirstState, _RenderedTrack
from bvr.errors import ModelError
from bvr.soundscape import SoundscapeAnalyzer, SoundscapeFrame
from bvr.timeline import RenderMode, TimelineClip, TrackKind
from bvr.vad import SpeechSegment

RATE = 16000


@pytest.fixture
def scene():
    d = object.__new__(Decomposer)
    d.config = DecompositionConfig(auto_download=False)
    d._progress_update = Mock()
    d._segmenter = SimpleNamespace(
        segments=Mock(side_effect=lambda x, rate: [SpeechSegment(0, len(x))])
    )
    frames = [
        SoundscapeFrame(
            k,
            k + 1,
            "music",
            0.96,
            0.85,
            scores=(("music", 0.96), ("singing", 0.03), ("animal", 0.1)),
        )
        for k in range(3)
    ]
    d._music_first_state = SimpleNamespace(
        route="turn_grouping",
        unresolved_overlap=False,
        vocal_music_intervals=(),
        unclassified_intervals=(),
        singing_rendered=None,
        mixture_frames=frames.copy(),
    )
    x = np.tile(np.array([0.1, -0.1], "f"), 3 * RATE // 2)
    tracks = []
    for name, start, end in (("b", 1250, 2250), ("a", 0, 500), ("c", 100, 300)):
        y = np.zeros_like(x)
        y[16 * start : 16 * end] = 0.03
        tracks.append(
            _RenderedTrack(
                name,
                TrackKind.SPEECH,
                name,
                y,
                RenderMode.SEPARATED_STEM,
                (TimelineClip(start, end),),
            )
        )
    return d, tracks, frames, x, x - sum(t.audio for t in tracks), 1.0


def test_only_real_unclaimed_audio_reaches_vad(scene):
    engine, _, _, _, residual, _ = scene
    residual.flags.writeable = False
    assert missed_dialogue(*scene)
    assert engine._segmenter.segments.call_count == 2
    for call, (a, b) in zip(
        engine._segmenter.segments.call_args_list,
        [(500, 1250), (2250, 3000)],
        strict=True,
    ):
        samples, rate = call.args
        assert rate == RATE
        np.testing.assert_array_equal(samples, residual[16 * a : 16 * b])
        assert not np.shares_memory(samples, residual)


@pytest.mark.parametrize("which", ["mix", "background"])
@pytest.mark.parametrize(
    "change",
    [
        {"speech_probability": 0.649},
        {"speech_probability": float("nan")},
        {"confidence": float("nan")},
        {"family": "singing"},
        {"events": (("Singing", 0.96),)},
        {"scores": (("music", 0.649), ("singing", 0.01))},
        {"scores": (("music", 1), ("singing", 0.10))},
        {"scores": (("music", 1), ("singing", 0), ("animal", 0.75))},
        {"scores": (("music", 1), ("singing", 0), ("music", 1))},
        {"scores": (("music", 1),)},
        {"scores": (("music", True), ("singing", 0))},
        {"start": 0.99},
        {"end": 2.01},
    ],
)
def test_both_observations_must_support_same_time(scene, which, change):
    d, _, frames, *_ = scene
    side = frames if which == "background" else d._music_first_state.mixture_frames
    side[1] = replace(side[1], **change)
    assert not missed_dialogue(*scene)
    d._segmenter.segments.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    [
        "vocal",
        "remix",
        "speech",
        "disabled",
        "other route",
        "no music",
        "no evidence",
        "covered",
        "no tracks",
        "empty clips",
        "reversed",
        "after end",
        "silent",
        "direct current",
        "extra sample",
        "threshold",
        "song",
        "unclassified",
        "overlap",
    ],
)
def test_ineligible_cases_skip_the_detector(scene, reason):
    d, tracks, frames, *_ = scene
    state = d._music_first_state
    if reason in ("vocal", "remix", "speech"):
        d.config = replace(d.config, single=reason)
    elif reason == "disabled":
        d.config = replace(d.config, enable_music_separation=False)
    elif reason == "other route":
        state.route = "overlap_separation"
    elif reason == "no music":
        d._music_first_state = None
    elif reason == "no evidence":
        frames.clear()
    elif reason == "covered":
        tracks[0] = replace(tracks[0], clips=(TimelineClip(0, 3000),))
    elif reason == "no tracks":
        tracks.clear()
    elif reason == "empty clips":
        tracks[0] = replace(tracks[0], clips=())
    elif reason == "reversed":
        tracks[0] = replace(tracks[0], clips=(TimelineClip(2250, 1250),))
    elif reason == "after end":
        tracks[0] = replace(tracks[0], clips=(TimelineClip(3000, 3001),))
    elif reason == "silent":
        scene[3][:] = scene[4][:] = 0
    elif reason == "direct current":
        scene[3][:] = scene[4][:] = 0.02
    elif reason == "extra sample":
        frames[-1] = state.mixture_frames[-1] = replace(frames[-1], end=3 + 1 / RATE)
    elif reason == "threshold":
        d.config = replace(d.config, min_speaker_track_seconds=1.5001)
    elif reason == "song":
        state.vocal_music_intervals = ((0.8, 1.0),)
    elif reason == "unclassified":
        state.unclassified_intervals = ((2.3, 2.9),)
    else:
        state.unresolved_overlap = True
    assert not missed_dialogue(*scene)
    d._segmenter.segments.assert_not_called()


def test_counterphase_or_stale_residual_is_not_an_empty_gap(scene):
    d, tracks, _, _, residual, _ = scene
    tracks[0].audio[RATE] = 0.2
    tracks[1].audio[RATE] = -0.2
    residual[-1] += 0.01
    assert not missed_dialogue(*scene)
    d._segmenter.segments.assert_not_called()


@pytest.mark.parametrize("gain", [0.125, 16])
@pytest.mark.parametrize("dbfs,expected", [(-54.99, True), (-55.01, False)])
def test_physical_level_and_unpadded_last_sample(scene, gain, dbfs, expected):
    d, tracks, frames, x, residual, _ = scene
    residual[:] = x[:] = np.sign(x) * gain * 10 ** (dbfs / 20)
    assert missed_dialogue(d, tracks, frames, x, residual, gain) is expected
    d._segmenter.segments.side_effect = lambda x, rate: [SpeechSegment(0, len(x) - 1)]
    assert not missed_dialogue(d, tracks, frames, x, residual, gain)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        None,
        [SpeechSegment(0, 12001)],
        [SpeechSegment(0, True)],
        [SpeechSegment(0, 12000), SpeechSegment(11000, 12000)],
        ModelError("vad"),
        OSError("vad"),
        RuntimeError("vad"),
        IndexError("vad"),
        KeyError("vad"),
        AttributeError("vad"),
        FloatingPointError("vad"),
    ],
)
def test_missing_or_invalid_voice_evidence_does_not_warn(scene, bad):
    scene[0]._segmenter.segments.side_effect = [[SpeechSegment(0, 12000)], bad]
    assert not missed_dialogue(*scene)


def test_host_error_is_not_a_detector_failure(scene):
    error = OSError("host")
    scene[0]._progress_update.side_effect = error
    with pytest.raises(OSError) as failure:
        missed_dialogue(*scene)
    assert failure.value is error
    scene[0]._segmenter.segments.assert_not_called()


def _fitted_state(mixture, residual, frames):
    return _MusicFirstState(
        vocals_scaled=mixture - residual,
        accompaniment_scaled=residual,
        vocal_music_intervals=(),
        music_intervals=((0, 3),),
        unclassified_intervals=(),
        mixture_frames=tuple(frames),
        mixture_labels_valid=True,
        vocal_music_confidence=0,
        music_confidence=0.96,
        reconstruction_error=0.01,
        route="turn_grouping",
        speech_turns=3,
        background_models=("spleeter", "audio-tagger"),
    )


@pytest.mark.parametrize("old_warning", [False, True])
def test_reuses_existing_labels_and_reports_once(scene, monkeypatch, old_warning):
    d, tracks, frames, mixture, residual, gain = scene
    d._semantic = object()
    d._extractor = None
    d._music_first_state = _fitted_state(mixture, residual, frames)
    if old_warning:
        frames = [replace(f, confidence=0.2, scores=(("music", 0.2),)) for f in frames]
    labels = Mock(return_value=frames)
    monkeypatch.setattr("bvr.soundscape.SoundscapeAnalyzer.frames", labels)
    _, warnings = d._background_tracks(
        residual, mixture, gain, 3.0, speech_tracks=tracks
    )
    assert warnings == ["possible_unresolved_speech_in_background"]
    labels.assert_called_once_with(residual, RATE)
    assert d._segmenter.segments.call_count == (0 if old_warning else 2)


@pytest.mark.parametrize("which", ["mix", "background"])
@pytest.mark.parametrize("singing", [0.02, 0.10, None, np.nan, -0.80, -np.inf, False])
def test_missing_or_invalid_raw_singing_score_cannot_become_a_zero(
    scene, singing, which
):
    d, tracks, frames, mixture, residual, gain = scene
    probabilities = {"Music": 0.96, "Speech": 0.85}
    # 让原始的歌声分数落在前五个标签外，不能只凭 events 判断。
    probabilities.update({f"noise {i}": 0.15 for i in range(5)})
    if singing is not None:
        probabilities["Singing"] = singing
    good = {"Music": 0.96, "Speech": 0.85, "Singing": 0.02}
    primary, background = (
        (probabilities, good) if which == "mix" else (good, probabilities)
    )
    d._semantic = SimpleNamespace(
        probabilities=Mock(side_effect=[primary] * 3 + [background] * 3)
    )
    d._extractor = None
    analyzer = MusicGapAnalyzer(d._semantic)
    frames = analyzer.frames(mixture, RATE)
    d._music_first_state = replace(
        _fitted_state(mixture, residual, frames),
        mixture_labels_valid=analyzer.labels_valid,
    )
    rendered, warnings = d._background_tracks(
        residual, mixture, gain, 3.0, speech_tracks=tracks
    )
    assert rendered[0].kind == TrackKind.BACKGROUND
    assert d._semantic.probabilities.call_count == 6
    assert bool(warnings) == (singing == 0.02)
    assert d._segmenter.segments.call_count == (2 if singing == 0.02 else 0)


@pytest.mark.parametrize("bad", [np.nan, 1.1, -0.8])
def test_validation_never_changes_public_frames(scene, bad):
    raw = {"Speech": 0.85, "Music": 0.96, "Singing": 0.02, "Cat": bad}
    assessor = SimpleNamespace(probabilities=Mock(return_value=raw))
    check = MusicGapAnalyzer(assessor)
    frames = check.frames(scene[3])
    assert not check.labels_valid
    assert assessor.probabilities.call_count == len(frames)
    old = SoundscapeAnalyzer(assessor).frames(scene[3])
    assert frames == old
    assert [asdict(f) for f in frames] == [asdict(f) for f in old]
    assert MusicGapAnalyzer(assessor).labels_valid
