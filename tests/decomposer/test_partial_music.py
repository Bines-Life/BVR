"""配乐下只分开能独立复核的两位主讲，不能凭相加还原旧轨就认定有人。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import partial_music as pm
from bvr.decomposer.types import _MusicFirstState, _SpeechCandidate
from bvr.soundscape import SoundscapeFrame
from bvr.vad import SpeechSegment

R = 16000


@pytest.fixture
def scene(monkeypatch):
    grid = np.arange(4 * R) / R
    images = np.array(
        [0.09 * np.sin(2 * np.pi * f * grid) for f in (151, 379, 911)], dtype=np.float32
    )
    a, b, bed = images
    a[: R // 4] = 0
    b[:R] = 0
    a[7 * R // 2 :] = 0
    b[7 * R // 2 :] = 0
    mix = images.sum(0)
    core = (1.0, 3.5)

    def candidate(x, origin):
        return _SpeechCandidate(
            x, ((*core, 0.96),), np.array([0.9, 0.1]), 0.96, (origin,)
        )

    def embed(x, rate):
        freq = np.argmax(abs(np.fft.rfft(x))) * rate / len(x)
        return np.eye(3)[np.argmin(abs(freq - np.array([151, 379, 911])))]

    def segments(x, _):
        indices = np.flatnonzero(abs(x) > 0.02)
        return (
            [SpeechSegment(int(indices[0]), int(indices[-1]) + 1)]
            if indices.size
            else []
        )

    def probabilities(y, rate):
        freqs = np.fft.rfftfreq(len(y), 1 / rate)
        power = abs(np.fft.rfft(y)) ** 2

        def score(mask):
            return 0.97 if power[mask].sum() > 0.2 * power.sum() else 0.01

        return {
            "Speech": score(freqs < 650),
            "Singing": 0.01,
            "Music": score(freqs >= 650),
        }

    labels = np.zeros((7, 200, 3))
    labels[:3, 50:175, :2] = 1
    labels[3:, 50:175, 0] = 1
    labels[3, 13:50, 0] = 1
    labels[5, 13:50, 0] = 1
    e = object.__new__(Decomposer)
    e.config = DecompositionConfig(auto_download=False)
    e.models = SimpleNamespace()
    e._gallery, e._gallery_warning = None, ""
    e._blind_separator = object()
    e._review_embedders = [SimpleNamespace(embed=embed) for _ in range(2)]
    e._semantic = SimpleNamespace(probabilities=probabilities)
    e._segmenter = SimpleNamespace(segments=segments)
    e._diarizer = SimpleNamespace(
        local_activity=lambda xs, _: (
            labels[: len(xs)],
            160 + np.arange(200) * 320,
            0.02,
        )
    )
    e._wideband = SimpleNamespace(
        root=None, asset=None, separate=lambda _: images[[2, 1, 0]]
    )
    e._analyze_candidate = candidate
    e._music_first_state = _MusicFirstState(
        vocals_scaled=a + b,
        accompaniment_scaled=bed.copy(),
        vocal_music_intervals=(),
        music_intervals=((0.0, 4.0),),
        unclassified_intervals=(),
        mixture_frames=tuple(
            SoundscapeFrame(
                i,
                i + 1,
                "music",
                0.9,
                0.92,
                scores=(("music", 0.96), ("singing", 0.02)),
            )
            for i in range(4)
        ),
        vocal_music_confidence=0.0,
        music_confidence=0.9,
        reconstruction_error=0.01,
        route="turn_grouping",
        speech_turns=2,
        speech_intervals=(core,),
        background_models=("spleeter",),
    )
    old = 0.82 * a + 0.93 * b
    old[:R] = 0
    tracks = [candidate(old, "old")]
    views = [images.copy(), images[[2, 1, 0]], images[[1, 2, 0]]]
    monkeypatch.setattr(
        pm,
        "wideband_checkpoint",
        lambda root, *, download, asset: None if download else object(),
    )
    monkeypatch.setattr(pm, "separation_views", lambda *_: views)
    return SimpleNamespace(
        e=e,
        mix=mix,
        images=images,
        labels=labels,
        tracks=tracks,
        old=old,
        views=views,
        run=lambda: pm.partial_music_dialogue(e, mix, tracks),
    )


def test_separate_only_original_interval_and_preserve_sum(scene):
    old = scene.old.copy()
    state = scene.e._music_first_state
    bed = state.accompaniment_scaled.copy()
    a, b = scene.run()
    assert all(t.origins == (pm.ORIGIN,) for t in (a, b))
    assert a.start == b.start == 1.0
    np.testing.assert_allclose(a.audio[R:] + b.audio[R:], old[R:], rtol=0, atol=1.0e-6)
    assert not a.audio[:R].any() and not b.audio[:R].any()
    assert pm.correlation(a.audio, b.audio) < 0.15
    np.testing.assert_array_equal(scene.old, old)
    np.testing.assert_array_equal(state.accompaniment_scaled, bed)
    assert scene.e._music_first_state is state


@pytest.mark.parametrize(
    "fault",
    [
        "no_wide",
        "rank",
        "not_finite",
        "shift",
        "catalog",
        "mode",
        "hidden",
        "gap",
        "no_music",
        "solo",
        "overlap",
        "swap",
        "same",
        "missing_vad",
        "old_first",
        "gain",
    ],
)
def test_insufficient_or_counterevidence(scene, monkeypatch, fault):
    e = scene.e
    match fault:
        case "no_wide":
            monkeypatch.setattr(pm, "wideband_checkpoint", lambda *a, **kw: None)
            e._wideband.separate = lambda *_: pytest.fail(
                "missing checkpoint cannot be loaded"
            )
        case "rank":
            e._wideband.separate = lambda _: scene.images[[0, 0, 2]]
        case "not_finite":
            e._wideband.separate = lambda _: np.full_like(scene.images, np.nan)
        case "shift":
            scene.views.pop()
        case "catalog":
            e._gallery = object()
        case "mode":
            e.config = replace(e.config, single="speech")
        case "hidden":
            e._music_first_state = replace(
                e._music_first_state, soundtrack_projection_intervals=((1.0, 2.0),)
            )
        case "gap":
            scene.tracks[0].clips = ((1.0, 2.0, 0.9), (2.2, 3.5, 0.9))
        case "no_music":
            f, *rest = e._music_first_state.mixture_frames
            e._music_first_state = replace(
                e._music_first_state,
                mixture_frames=(
                    replace(f, scores=(("music", 0.0), ("singing", 0.65))),
                    *rest,
                ),
            )
        case "solo":
            scene.labels[2, :, 1] = 0
        case "overlap":
            scene.labels[5, 70:75, 2] = 1
        case "swap":
            scene.labels[6, 70:75, :] = [0, 1, 0]
        case "same":
            e._review_embedders[1].embed = lambda *_: np.array([1.0, 0.0])
        case "missing_vad":
            e._segmenter.segments = lambda *_: []
        case "old_first":
            scene.old[35] = 0.05
        case "gain":
            e.config = replace(e.config, min_track_rms_dbfs=-12)
    old = scene.old.copy()
    assert scene.run() is None
    np.testing.assert_array_equal(scene.old, old)


def test_old_word_needs_support_before_projecting(scene):
    # 一致的两路估计同时漏掉了一个旧词，后续将差额分摊会伪造对应关系。
    part = slice(2 * R, 2 * R + R // 8)
    y = scene.images[:2].copy()
    y[:, part] = 0
    assert not pm._explains_old(scene.old[R : 3 * R], y[:, R : 3 * R], R, -40)
    y[:, 2 * R : 3 * R] = scene.images[2, 2 * R : 3 * R]
    assert not pm._explains_old(scene.old[R : 3 * R], y[:, R : 3 * R], R, -40)


def test_cancelling_signals_cannot_fake_local_support(scene):
    a, b = scene.images[:2]
    assert not pm._local_support(
        scene.old, np.stack([4 * a, scene.old - 4 * a]), R, -40
    )
    assert not pm._local_support(
        scene.old, np.stack([4 * b, scene.old - 4 * b]), R, -40
    )


@pytest.mark.parametrize("freq", [315, 420, 720])
@pytest.mark.parametrize("at_end", [False, True])
def test_nearby_other_speaker_or_song_stays_outside_tracks(scene, freq, at_end):
    start = 7 * R // 2 if at_end else R // 4
    length = int(0.35 * R)
    section = slice(start, start + length)
    scene.images[0, section] = 0.09 * np.sin(2 * np.pi * freq * np.arange(length) / R)
    scene.views[0][:] = scene.images
    scene.views[1][:] = scene.images[[2, 1, 0]]
    scene.views[2][:] = scene.images[[1, 2, 0]]
    scene.mix[:] = scene.images.sum(0)
    scene.e._music_first_state = replace(
        scene.e._music_first_state, vocals_scaled=scene.images[:2].sum(0)
    )
    frame = round(start / R * 50)
    scene.labels[3, frame : frame + 17] = [0, 1, 0]
    for t in scene.run() or scene.tracks:
        assert not t.audio[:R].any() and not t.audio[7 * R // 2 :].any()
        assert t.start == 1 and t.clips[-1][1] == 3.5


@pytest.mark.parametrize(
    "invalid", [None, [None], [SpeechSegment(1.0, 6432)], [SpeechSegment(True, 6432)]]
)
def test_invalid_segmenter_response_keeps_original(scene, invalid):
    scene.e._segmenter.segments = lambda *_: invalid
    assert scene.run() is None


@pytest.mark.parametrize("seconds", [0.08, 0.12, 0.15])
def test_unrelated_local_waveform_cannot_be_shared_as_speech(scene, seconds):
    # 两套估计在这里都有与旧轨相近的功率，却都没估计出旧轨的短音。
    start = round(2.25 * R)
    n = round(seconds * R)
    sl = slice(start, start + n)
    scene.old[sl] = 0.11 * np.sin(2 * np.pi * 420 * np.arange(n) / R)
    scene.mix[sl] = scene.old[sl] + scene.images[2, sl]
    scene.e._music_first_state.vocals_scaled[sl] = scene.old[sl]
    assert not pm._explains_old(
        scene.old[R : 7 * R // 2], scene.images[:2, R : 7 * R // 2], R, -40
    )
    assert scene.run() is None
