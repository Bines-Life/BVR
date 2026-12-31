"""重叠复核不得借同一条证据臆造说话人或覆写独立话轮。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import continuous_music as cm
from bvr.decomposer import music_overlap
from bvr.decomposer.music_overlap_evidence import MusicPair
from bvr.decomposer.types import _MusicFirstState, _SpeechCandidate
from bvr.soundscape import SoundscapeFrame

RATE = 16000


@pytest.fixture
def scene(monkeypatch):
    # 三个正交频带，标签、说话人和分离器都使用受控替身。
    grid = np.arange(4 * RATE) / RATE
    images = np.array(
        [0.08 * np.sin(2 * np.pi * f * grid) for f in (200, 450, 900)], dtype=np.float32
    )
    a, b, bed = images
    mix = images.sum(axis=0)

    def slot(x):
        freq = np.argmax(np.abs(np.fft.rfft(x))) * RATE / len(x)
        return int(np.argmin(abs(freq - np.array([200, 450, 900]))))

    def probabilities(x, _):
        song = slot(x) == 2
        return {
            "Speech": 0.05 if song else 0.98,
            "Music": 0.98 if song else 0.05,
            "Singing": 0.0,
        }

    e = object.__new__(Decomposer)
    e.config = DecompositionConfig(auto_download=False)
    e.models = SimpleNamespace()
    e._gallery, e._gallery_warning = None, ""
    e._semantic = SimpleNamespace(probabilities=probabilities)
    e._blind_separator = object()
    e._review_embedders = [
        SimpleNamespace(embed=lambda x, _: np.eye(3)[slot(x)]) for _ in range(2)
    ]
    e._wideband = SimpleNamespace(
        root=None, asset=None, separate=lambda _: images[[2, 0, 1]]
    )
    labels = np.zeros((4, 200, 3))
    labels[:2, :, :2] = 1
    labels[2:, :, 0] = 1
    e._diarizer = SimpleNamespace(
        local_activity=lambda *_: (labels, 160 + np.arange(200) * 320, 0.02)
    )
    e._music_first_state = _MusicFirstState(
        vocals_scaled=a + b,
        accompaniment_scaled=bed.copy(),
        vocal_music_intervals=(),
        music_intervals=((0.0, 4.0),),
        unclassified_intervals=(),
        mixture_frames=(
            SoundscapeFrame(0, 4, "music", 0.8, 0.8, scores=(("singing", 0.0),)),
        ),
        vocal_music_confidence=0.0,
        music_confidence=0.95,
        reconstruction_error=0.0,
        route="turn_grouping",
        speech_turns=2,
        speech_intervals=((0.0, 2.0), (2.0, 4.0)),
        background_models=("spleeter",),
    )

    def candidate(x, s=0.0, end=4.0):
        y = np.zeros_like(x)
        y[round(s * RATE) : round(end * RATE)] = x[round(s * RATE) : round(end * RATE)]
        return _SpeechCandidate(
            y, ((s, end, 0.95),), np.eye(3)[slot(x)], 0.95, ("test",)
        )

    old = [candidate(a + 0.4 * b, 0, 2), candidate(0.4 * a + b, 2, 4)]
    pair = MusicPair([candidate(a), candidate(b)], bed.copy(), False)
    monkeypatch.setattr(music_overlap, "verified_music_pair", lambda *_: None)
    monkeypatch.setattr(cm, "verified_music_pair", lambda *_: pair)
    monkeypatch.setattr(
        cm,
        "separation_views",
        lambda *_: [images, images[[2, 1, 0]], images[[1, 2, 0]]],
    )
    monkeypatch.setattr(
        cm,
        "wideband_checkpoint",
        lambda root, *, asset, download: None if download else "cached",
    )
    return SimpleNamespace(
        engine=e, images=images, old=old, pair=pair, labels=labels, mix=mix
    )


def _run(scene, channels=1):
    return music_overlap.recover_music_overlap(
        scene.engine,
        SimpleNamespace(channels=channels),
        scene.mix,
        1,
        scene.old,
        scene.mix - sum(c.audio for c in scene.old),
    )


def test_all_estimates_agree_after_permutation(scene):
    old = [x.audio.copy() for x in scene.old]
    result, bg = _run(scene)
    assert len(result) == 2 and all(cm.ORIGIN in c.origins for c in result)
    for i, previous in enumerate(old):
        np.testing.assert_array_equal(previous, scene.old[i].audio)
        np.testing.assert_array_equal(result[i].audio, scene.images[i])
    np.testing.assert_allclose(bg, scene.images[2], atol=1e-6)
    assert scene.engine._music_first_state.route == "verified_overlap"
    assert scene.engine._music_first_state.verified_overlap_intervals == ((0.0, 4.0),)


@pytest.mark.parametrize(
    "cfg",
    [
        {"single": "vocal"},
        {"single": "remix"},
        {"num_speakers": 2},
        {"max_speakers": 1},
        {"identity_review": "off"},
        {"enable_diarization": False},
        {"enable_blind_speaker_separation": False},
        {"gallery_guided": True},
        {"min_track_rms_dbfs": -10.0},
    ],
)
def test_custom_routes_keep_old_split(scene, cfg):
    scene.engine.config = replace(scene.engine.config, **cfg)
    result, _ = _run(scene)
    assert all(result[i] is t for i, t in enumerate(scene.old))


@pytest.mark.parametrize(
    "problem",
    [
        "stereo",
        "voiced_music",
        "unclassified",
        "registered",
        "silence",
        "no_wide",
        "same_identity",
        "switch",
        "extra_voice",
        "lost",
        "missed",
        "two_labels",
        "third_label",
        "disjoint",
        "missing_labels",
        "bad_wave",
        "bad_vote",
        "shared_vote",
        "contradictory_slice",
        "sung_subwindow",
        "timeout",
    ],
)
def test_reject_invalid_or_incomplete_evidence(scene, monkeypatch, problem):
    e = scene.engine
    _, b, bed = scene.images
    match problem:
        case "voiced_music":
            e._music_first_state = replace(
                e._music_first_state, vocal_music_intervals=((1.0, 1.1),)
            )
        case "unclassified":
            e._music_first_state = replace(
                e._music_first_state, unclassified_intervals=((1.0, 1.1),)
            )
        case "registered":
            scene.old[0].speaker_id = "known"
        case "silence":
            scene.old[0].clips = ((0.0, 1.8, 0.9),)
        case "no_wide":
            monkeypatch.setattr(cm, "wideband_checkpoint", lambda *a, **kw: None)
        case "same_identity":
            e._review_embedders[1].embed = lambda *_: np.array([1.0, 0.0])
        case "switch":
            # 下半句属于另一人。
            scene.pair.speakers[0].audio[2 * RATE :] = b[2 * RATE :]
        case "extra_voice":
            scene.old[0].audio[RATE : RATE + RATE // 2] += (
                1.5 * bed[RATE : RATE + RATE // 2]
            )
        case "lost":
            scene.old[1].audio[:] = 0.0
        case "missed":
            scene.pair.speakers[1].clips = ((0.0, 1.9, 0.9),)
        case "two_labels":
            scene.labels[2, 10, 1] = 1
        case "third_label":
            scene.labels[0, 20, 2] = 1
        case "disjoint":
            scene.labels[0, :100, 1] = 0
            scene.labels[1, 100:, 1] = 0
        case "missing_labels":
            e._diarizer.local_activity = lambda *_: None
        case "bad_wave":
            scene.pair.speakers[0].audio[200] = np.nan
        case "bad_vote":
            e._wideband.separate = lambda _: scene.images[:2]
        case "shared_vote":
            e._wideband.separate = lambda _: scene.images[[1, 1, 2]]
        case "contradictory_slice":
            # 其余 92% 完全相同，局部丢词仍应驳回。
            alt = scene.images.copy()
            alt[0, 5120:10240] = 0
            e._wideband.separate = lambda _: alt
        case "sung_subwindow":
            score = e._semantic.probabilities
            e._semantic.probabilities = lambda x, r: {
                **score(x, r),
                "Singing": float(len(x) < 2 * RATE),
            }
        case "timeout":

            def fail(_):
                raise RuntimeError("missing model")

            e._wideband.separate = fail
        case "stereo":
            # 双声道走原空间算法。此处只验证新的二次回退不会接管。
            def fail_if_used(*a, **kw):
                pytest.fail("stereo")

            monkeypatch.setattr(music_overlap, "continuous_pair", fail_if_used)
            scene.engine._music_first_state = replace(
                e._music_first_state, speech_intervals=()
            )
            master = SimpleNamespace(
                channels=2, samples=np.column_stack([scene.mix] * 2), sample_rate=RATE
            )
            music_overlap.recover_music_overlap(e, master, scene.mix, 1, scene.old, bed)
            return

    original = e._music_first_state
    result, bg = _run(scene)
    assert e._music_first_state is original
    assert all(t is result[i] for i, t in enumerate(scene.old))
    np.testing.assert_array_equal(bg, scene.mix - sum(t.audio for t in scene.old))
