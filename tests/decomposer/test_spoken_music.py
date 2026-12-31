"""逐项撤掉候选发言的证据。不能误转移歌声，也不能新建重复身份。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.spoken_music import ORIGIN, spoken_turn
from bvr.decomposer.types import _ClassifiedVocalRegion, _SpeechCandidate
from bvr.soundscape import SoundscapeFrame
from bvr.vad import SpeechSegment

RATE = 16000


@pytest.fixture
def trial():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False)
    engine.models = SimpleNamespace()
    engine._gallery, engine._gallery_warning = None, ""
    engine._segmenter = SimpleNamespace(
        segments=lambda x, _: [SpeechSegment(0, len(x))]
    )
    engine._diarizer = SimpleNamespace(
        local_activity=lambda layers, _: (
            np.ones((len(layers), 150, 1)),
            np.arange(150) * 320 + 160,
            0.02,
        )
    )
    # 伴奏、整段人声、两半人声，四次独立观察。
    music = {"Speech": 0.1, "Music": 0.81, "Singing": 0.01}
    speech = {"Speech": 0.94, "Music": 0.07, "Singing": 0.03}
    readings = [music, speech.copy(), speech.copy(), speech.copy()]
    engine._semantic = SimpleNamespace(probabilities=lambda *_: readings.pop(0))

    def embed(x, _):
        return np.eye(2)[int(np.std(np.diff(x)) > 0.04)]

    engine._review_embedders = [SimpleNamespace(embed=embed) for _ in range(2)]
    engine._embed_track = lambda x, _: embed(x, RATE)
    t = np.arange(RATE * 7) / RATE
    vocal = 0.1 * np.sin(2 * np.pi * 180 * t)
    vocal[: 3 * RATE] = vocal[6 * RATE :] = 0
    prior = 0.1 * np.sin(2 * np.pi * 2100 * t)
    prior[2 * RATE :] = 0
    existing = _SpeechCandidate(
        prior, ((0.0, 2.0, 0.88),), np.array([0.0, 1.0]), 0.88, (), cluster_id=3
    )
    args = {
        "engine": engine,
        "region": _ClassifiedVocalRegion(3, 6, "vocal_music", 0.75, 0.38, 0.75, 0.04),
        "interval": (2.8, 6.2),
        "vocal": vocal,
        "accompaniment": 0.06 * np.sin(2 * np.pi * 550 * t),
        "frames": [
            SoundscapeFrame(i, i + 1, "music", 0.75, 0.38, scores=(("singing", 0.03),))
            for i in range(7)
        ],
        "existing": [existing],
    }
    return args, readings


def test_transfer_reuses_audio_without_changing_the_other_speaker(trial):
    args, readings = trial
    before = args["vocal"].copy()
    c = spoken_turn(**args)
    assert c is not None and ORIGIN in c.origins
    assert c.audio is args["vocal"]
    np.testing.assert_array_equal(before, c.audio)
    assert c.clips == ((2.8, 6.2, 0.94),)
    assert c.cluster_id == 4 and args["existing"][0].cluster_id == 3
    assert not readings


@pytest.mark.parametrize(
    "change",
    [
        {"single": "vocal"},
        {"single": "speech"},
        {"single": "remix"},
        {"num_speakers": 2},
        {"max_speakers": 1},
        {"speaker_count_mode": "threshold"},
        {"identity_review": "off"},
        {"enable_diarization": False},
        {"enable_music_separation": False},
        {"gallery_guided": True},
        {"cinematic_vocals": True},
        {"min_speaker_track_seconds": 3.1},
        {"semantic_speech_threshold": 0.99},
    ],
)
def test_respects_route_and_user_settings(trial, change):
    args, _ = trial
    args["engine"].config = replace(args["engine"].config, **change)
    assert spoken_turn(**args) is None


@pytest.mark.parametrize(
    "index,bad",
    [
        (0, {"Music": 0.2}),
        (0, {"Speech": 0.77}),
        (0, {"Singing": 0.2}),
        (1, {"Speech": 0.65}),
        (1, {"Music": 0.51}),
        (2, {"Singing": 0.3}),
        # 一整段及前半均像对白，后半已转为演唱。
        (3, {"Singing": 0.79, "Speech": 0.046}),
        (3, {"Singing": np.nan}),
        (2, {}),
    ],
)
def test_sung_or_uncertain_subwindow_vetoes_whole_transfer(trial, index, bad):
    args, readings = trial
    if bad:
        readings[index].update(bad)
    else:
        del readings[index]["Singing"]
    assert spoken_turn(**args) is None


@pytest.mark.parametrize(
    "issue",
    [
        "missing_frames",
        "singing_frame",
        "weak_speech",
        "raw_singing",
        "nearby",
        "padding",
        "same",
        "prior_match",
        "speaker_change",
        "ambiguous",
        "unavailable",
        "partial",
        "diarization",
        "overlap",
        "vad",
        "vad_duplicate",
        "invalid",
        "zero",
        "gallery",
    ],
)
def test_missing_or_conflicting_identity_and_speech_evidence(trial, issue):
    args, _ = trial
    eng = args["engine"]
    prev = args["existing"][0]
    match issue:
        case "missing_frames":
            args["frames"].pop(4)
        case "singing_frame":
            args["frames"][4] = replace(args["frames"][4], scores=(("singing", 0.2),))
        case "weak_speech":
            args["region"] = replace(args["region"], speech_probability=0.01)
        case "raw_singing":
            args["region"] = replace(args["region"], singing_probability=0.3)
        case "nearby":
            prev.clips = ((0, 2.72, 0.9),)
        case "padding":
            args["vocal"][round(2.8 * RATE) : 3 * RATE] = 0.4
        case "same":
            prev.embedding = np.array([1.0, 0.0])
        case "prior_match":
            # 聚类质心不同，但一个历史片段在第二模型中仍像是同一人。
            eng._review_embedders[1].embed = lambda *_: np.array([1.0, 0.0])
        case "speaker_change":
            args["vocal"][9 * RATE // 2 : 6 * RATE] = prev.audio[: 3 * RATE // 2]
        case "ambiguous":
            prev.identity_ambiguous = True
        case "unavailable":
            eng._identity_models = lambda: (None, {})
        case "partial":
            eng._review_embedders.pop()
        case "diarization":
            eng._diarizer.local_activity = lambda *_: None
        case "overlap":
            eng._diarizer.local_activity = lambda *_: (
                np.ones((1, 10, 2)),
                np.arange(10),
                0.02,
            )
        case "vad":
            eng._segmenter.segments = lambda *_: [SpeechSegment(0, RATE)]
        case "vad_duplicate":
            eng._segmenter.segments = lambda *_: [SpeechSegment(0, RATE)] * 3
        case "invalid":
            eng._review_embedders[0].embed = lambda *_: np.array([np.nan, 0.0])
        case "zero":
            args["vocal"][:] = 0
        case "gallery":
            eng._gallery = object()
    assert spoken_turn(**args) is None


@pytest.mark.parametrize(
    "issue",
    [
        "disjoint",
        "tails",
        "partial",
        "vad_gap",
        "irregular",
        "overlap_slot",
        "bad_hop",
        "nan",
        "oversize",
        "repeated",
    ],
)
def test_single_speaker_observations_must_agree_on_the_actual_samples(trial, issue):
    args, _ = trial

    def observe(layers, offset):
        centers = 160 + 320 * np.arange(150)
        labels = np.ones((1, 150, 1))
        match issue:
            case "disjoint":
                labels[:] = 0
                if offset:
                    labels[0, -10:] = 1
                else:
                    labels[0, :10] = 1
            case "tails":
                labels[0, 7:] = 0
            case "partial":
                # 各自有 80% 支持，但只有 60% 重叠。
                if offset:
                    labels[0, 120:] = 0
                else:
                    labels[0, :30] = 0
            case "vad_gap":
                labels[0, :30] = 0
            case "irregular":
                centers[3] += 5
            case "overlap_slot":
                labels = np.repeat(labels, 2, axis=2)
                labels[0, 1:, 1] = 0
            case "nan":
                labels[0, 2, 0] = np.nan
            case "oversize":
                centers += RATE
            case "repeated":
                centers[:] = 0
        return labels, centers, np.nan if issue == "bad_hop" else 0.02

    args["engine"]._diarizer.local_activity = observe
    if issue == "vad_gap":
        args["engine"]._segmenter.segments = lambda *_: [SpeechSegment(0, 120 * 320)]
    assert spoken_turn(**args) is None


@pytest.mark.parametrize("threshold,accepted", [(-23.1, True), (-23.0, False)])
def test_voice_level_is_checked_before_renormalization(trial, threshold, accepted):
    args, _ = trial
    eng = args["engine"]
    eng.config = replace(eng.config, min_track_rms_dbfs=threshold)
    assert (spoken_turn(**args) is not None) == accepted


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_padding_also_needs_to_be_finite(trial, value):
    args, _ = trial
    args["vocal"][3 * RATE - 1] = value
    assert spoken_turn(**args) is None
