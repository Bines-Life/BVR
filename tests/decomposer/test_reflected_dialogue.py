"""孤立的歌唱标签不足以把对白归入伴奏，缺少交叉证据也不能删除原轨。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import reflected_dialogue as rd
from bvr.decomposer.types import _MusicFirstState, _SpeechCandidate
from bvr.soundscape import SoundscapeFrame

RATE = 16000


@pytest.fixture
def scene(monkeypatch):
    x = np.arange(4 * RATE) / RATE
    images = np.array(
        [0.09 * np.sin(2 * np.pi * x * f) for f in (157, 370)], dtype=np.float32
    )
    images[:, :1600] = images[:, -1600:] = 0.0
    a, b = images
    mix = a + b

    def embed(y, rate):
        freq = np.argmax(abs(np.fft.rfft(y))) * rate / len(y)
        return np.eye(2)[int(freq > 250)]

    def candidate(y, origin):
        return _SpeechCandidate(
            y, ((0.25, 3.75, 0.95),), embed(y, RATE), 0.95, (origin,)
        )

    e = object.__new__(Decomposer)
    e.config = DecompositionConfig(auto_download=False)
    e.models = SimpleNamespace()
    e._gallery, e._gallery_warning = None, ""
    e._semantic = SimpleNamespace(
        probabilities=lambda *_: {"Speech": 0.99, "Music": 0.01, "Singing": 0.0}
    )
    e._blind_separator = object()
    e._pair_separator = SimpleNamespace(
        root=None, asset=None, separate=lambda _: images[::-1] * 0.75
    )
    e._review_embedders = [SimpleNamespace(embed=embed) for _ in range(2)]
    e._analyze_candidate = candidate
    labels = np.zeros((5, 200, 3))
    labels[:, :, 0] = 1
    labels[0, :, 1] = 1
    e._diarizer = SimpleNamespace(
        local_activity=lambda *_: (labels, 160 + np.arange(200) * 320, 0.02)
    )
    e._music_first_state = _MusicFirstState(
        vocals_scaled=a,
        accompaniment_scaled=b,
        vocal_music_intervals=(),
        music_intervals=((1.0, 2.0),),
        unclassified_intervals=(),
        mixture_frames=tuple(
            SoundscapeFrame(
                i,
                i + 1,
                "unknown",
                0.5,
                0.8,
                scores=(("singing", 0.6 if i == 1 else 0.05), ("music", 0.02)),
            )
            for i in range(4)
        ),
        vocal_music_confidence=0.0,
        music_confidence=0.6,
        reconstruction_error=0.0,
        route="turn_grouping",
        speech_turns=1,
        speech_intervals=((0.25, 3.75),),
        background_models=("spleeter",),
    )
    views = np.stack((a, b, np.zeros_like(a)))
    monkeypatch.setattr(
        rd, "separation_views", lambda *_: [views, views[[2, 0, 1]], views[[1, 0, 2]]]
    )
    monkeypatch.setattr(
        rd,
        "wideband_checkpoint",
        lambda _, *, download, asset: None if download else object(),
    )
    monkeypatch.setattr(
        rd,
        "estimate_echo",
        lambda *_: SimpleNamespace(taps=((800, 0.2),), invert=lambda y: y),
    )
    tracks = [candidate(a.copy(), "old")]
    return SimpleNamespace(
        e=e,
        images=images,
        mix=mix,
        tracks=tracks,
        labels=labels,
        run=lambda: rd.reflected_dialogue(e, mix, tracks),
    )


def test_evidence_agrees_and_old_order_survives(scene):
    original = scene.tracks[0].audio.copy()
    tracks, residual = scene.run()
    assert len(tracks) == 2
    for i, t in enumerate(tracks):
        np.testing.assert_allclose(t.audio, scene.images[i], atol=1e-6)
        assert t.cluster_id == i and t.origins == (rd.ORIGIN,)
        assert len(t.clips) == 1 and t.start < 0.25 and t.clips[0][1] > 3.75
    np.testing.assert_allclose(residual, 0, atol=1e-6)
    np.testing.assert_array_equal(original, scene.tracks[0].audio)
    assert scene.e._music_first_state is not None


@pytest.mark.parametrize(
    "settings",
    [
        {"max_speakers": 1},
        {"num_speakers": 2},
        {"identity_review": "off"},
        {"single": "speech"},
        {"single": "remix"},
        {"enable_blind_speaker_separation": False},
        {"enable_diarization": False},
        {"enable_music_separation": False},
        {"enable_blind_speaker_discovery": False},
        {"min_track_rms_dbfs": -12},
    ],
)
def test_config_respected(scene, settings):
    scene.e.config = replace(scene.e.config, **settings)
    assert scene.run() is None


@pytest.mark.parametrize(
    "name",
    [
        "soundtrack_completed_dialogue",
        "soundtrack_returned_words",
        "vocal_music_intervals",
        "transferred_singing_intervals",
        "verified_overlap_intervals",
        "spatial_overlap_intervals",
        "unclassified_intervals",
    ],
)
def test_existing_decisions_have_priority(scene, name):
    scene.e._music_first_state = replace(
        scene.e._music_first_state, **{name: ((0.1, 0.5),)}
    )
    assert scene.run() is None


@pytest.mark.parametrize(
    "changes",
    [
        {"speech_probability": 0.4},
        {"speech_probability": np.nan},
        {"events": (("Music", np.nan),)},
        {"events": None},
        {"events": (("Music", None),)},
        {"scores": (("music",), ("singing", 0.0))},
        {"scores": None},
        {"start": 1.1},
        {"end": float("inf")},
        {"scores": (("music", 0.03),)},
        {"scores": (("singing", 0.6), ("music", 0.4))},
        {"scores": (("singing", 0.6), ("music", np.nan))},
    ],
)
def test_incomplete_or_musical_frames(scene, changes):
    st = scene.e._music_first_state
    f, g, h, j = st.mixture_frames
    scene.e._music_first_state = replace(
        st, mixture_frames=(f, replace(g, **changes), h, j)
    )
    assert scene.run() is None


@pytest.mark.parametrize("events", [(), (("Music", 0.0),)])
def test_empty_prediction_in_unrelated_frame(scene, events):
    st = scene.e._music_first_state
    f, *rest = st.mixture_frames
    empty = replace(
        f,
        confidence=0.0,
        events=events,
        speech_probability=0.0,
        scores=(("music", 0.0), ("singing", 0.0)),
    )
    scene.e._music_first_state = replace(st, mixture_frames=(empty, *rest))
    assert scene.run() is None


def test_repeated_singing_labels(scene):
    st = scene.e._music_first_state
    f, g, h, j = st.mixture_frames
    scene.e._music_first_state = replace(
        st, mixture_frames=(f, g, replace(h, scores=g.scores), j)
    )
    assert scene.run() is None


def test_whole_speech_cannot_cover_unknown_local_scores(scene):
    # 不得把局部缺失的 Music 当零。
    scene.e._semantic.probabilities = lambda x, _: {
        "Speech": 0.95,
        "Singing": 0.01,
        **({"Music": 0.01} if len(x) == len(scene.mix) else {}),
    }
    assert scene.run() is None


def test_third_speaker_replacing_one_slot(scene):
    scene.labels[0, 100:115, 1:] = [0, 1]
    assert scene.run() is None


def test_vad_must_overlap_diarization(scene):
    scene.labels[0, :24, 1] = 0
    scene.labels[0, 95:115, 1] = 0
    scene.labels[0, 168:, 1] = 0
    orig = scene.e._analyze_candidate
    spans = iter([(0.15, 2.55), (1.45, 3.85)])
    scene.e._analyze_candidate = lambda *a: replace(
        orig(*a), clips=((*next(spans), 0.95),)
    )
    assert scene.run() is None


def test_same_identity_or_invalid_embedding(scene):
    scene.e._review_embedders[1].embed = lambda *_: np.array([0.0, 1.0])
    assert scene.run() is None
    scene.e._review_embedders[1].embed = lambda *_: np.array([0.0, np.nan])
    assert scene.run() is None


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "shape",
        "rank",
        "nan",
        "conflict",
        "copy",
        "echo",
        "different_echo",
        "speaker",
    ],
)
def test_bad_model_or_disagreement_preserves_old_track(scene, monkeypatch, bad):
    a = scene.images[0]
    sep = scene.e._pair_separator
    if bad == "missing":
        monkeypatch.setattr(rd, "wideband_checkpoint", lambda *a, **kw: None)
        sep.separate = lambda _: pytest.fail("missing model must not be loaded")
    elif bad == "shape":
        sep.separate = lambda _: scene.images[:, :-1]
    elif bad == "rank":
        sep.separate = lambda _: np.stack([a, a])
    elif bad == "nan":
        sep.separate = lambda _: np.full_like(scene.images, np.nan)
    elif bad == "conflict":
        monkeypatch.setattr(
            rd, "stable_groups", lambda *_: [scene.images, np.stack([a, a])]
        )
    elif bad == "copy":
        monkeypatch.setattr(rd, "_moving_copy", lambda *_: True)
    elif bad == "echo":
        monkeypatch.setattr(rd, "estimate_echo", lambda *_: None)
    elif bad == "different_echo":
        lags = iter([800, 810])
        monkeypatch.setattr(
            rd, "estimate_echo", lambda *_: SimpleNamespace(taps=((next(lags), 0.2),))
        )
    elif bad == "speaker":
        scene.tracks[0].speaker_id = "known"
    original = scene.tracks[0].audio.copy()
    assert scene.run() is None
    np.testing.assert_array_equal(scene.tracks[0].audio, original)


def test_local_word_not_hidden_by_average_or_another_gap(scene):
    old = scene.tracks[0].audio
    tracks = [replace(scene.tracks[0], audio=x.copy()) for x in scene.images]
    residual = np.zeros_like(old)
    residual[-1200:] = 0.011
    assert rd.rms_dbfs(residual) < -55
    assert not rd._retained(scene.e, old, tracks, residual)
    residual[:] = 0.0
    for t in tracks:
        t.audio[16000:17600] = 0
    assert not rd._retained(scene.e, old, tracks, residual)


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_interjection_in_only_one_estimate(scene, index):
    scene.labels[index, 105:115, :] = [0, 1, 0]
    assert scene.run() is None


def test_a_local_word_and_bed_need_independent_support(scene):
    scene.tracks[0].clips = ((0.25, 2.9, 0.9), (2.9, 3.75, 0.8))
    assert scene.run() is not None
    scene.tracks[0].audio[round(2.9 * RATE) :] = scene.images[1, round(2.9 * RATE) :]
    assert scene.run() is None


@pytest.mark.parametrize(
    "speech,music,singing", [(0.4, 0.35, 0.0), (0.73, 0.76, 0.03), (0.75, 0.48, 0.22)]
)
def test_no_clear_spoken_bed(scene, speech, music, singing):
    scene.e._semantic.probabilities = lambda x, _: (
        {"Speech": speech, "Music": music, "Singing": singing}
        if len(x) == len(scene.mix) // 2
        else {"Speech": 0.99, "Music": 0.03, "Singing": 0.0}
    )
    assert scene.run() is None


def test_silence_valid_residual_not_invalid_floats(scene):
    old = scene.tracks[0].audio
    tracks = [replace(scene.tracks[0], audio=x.copy()) for x in scene.images]
    residual = np.zeros_like(old)
    assert rd._retained(scene.e, old, tracks, residual)
    residual[123] = np.nan
    assert not rd._retained(scene.e, old, tracks, residual)


@pytest.mark.parametrize("part", [slice(65, 135), slice(3, None), slice(None, -3)])
def test_limited_grid_cannot_rule_out_a_new_speaker(scene, part):
    centers = 160 + np.arange(200) * 320
    scene.e._diarizer.local_activity = lambda *_: (
        scene.labels[:, part],
        centers[part],
        0.02,
    )
    assert scene.run() is None


def test_missing_slot_or_inconsistent_hop(scene):
    centers = 160 + np.arange(200) * 320
    for reading in (
        (scene.labels[:, :, :2], centers, 0.02),
        (scene.labels, centers, 0.02001),
        (scene.labels, centers, None),
        (scene.labels, centers),
    ):
        scene.e._diarizer.local_activity = lambda *_, value=reading: value
        assert scene.run() is None


@pytest.mark.parametrize(
    "bad", [None, 1.0, np.empty(0), np.zeros((2, 2)), np.array(["bad"]), np.array(1.2)]
)
def test_invalid_identity_output_keeps_tracks(scene, bad):
    scene.e._review_embedders[1].embed = lambda *_: bad
    assert scene.run() is None


def _explicit_readers(scene, *, change=lambda r: r):
    from unittest.mock import Mock

    e = scene.e
    e.config = replace(e.config, num_speakers=2)
    sep, diarizer = e._pair_separator, e._diarizer
    sep.separate_cached = Mock(side_effect=sep.separate)
    sep.separate = lambda *_: pytest.fail("pair review cannot download")
    diarizer.local_activity = lambda *_: pytest.fail("cannot use the forced clusters")

    def read(signals, offset):
        assert len(signals) == 5
        centers = np.arange(495, 160000, 270) - offset
        centers = centers[(centers >= 0) & (centers < len(signals[0]))]
        labels = np.zeros((len(signals), len(centers), 3), np.uint8)
        labels[:, :, 0] = 1
        labels[0, :, 1] = 1
        reading = labels, centers, 270 / RATE
        return change(reading) if offset else reading

    diarizer.pair_activity = Mock(side_effect=read)
    return diarizer.pair_activity


def test_explicit_pair_preserves_evidence_order_and_scope(scene):
    from bvr.decomposer.single_music_track import single_music_track
    from bvr.decomposer.solo_turns import can_group_turns

    read = _explicit_readers(scene)
    assert not can_group_turns(scene.e)
    assert single_music_track(scene.e, scene.mix, scene.tracks) is None
    tracks, residual = scene.run()
    assert [c.args[1] for c in read.call_args_list] == [0, RATE]
    assert len(tracks) == 2
    for i, t in enumerate(tracks):
        np.testing.assert_allclose(t.audio, scene.images[i], atol=1e-6)
        assert t.cluster_id == i and t.origins == (rd.ORIGIN,)
    np.testing.assert_allclose(residual, 0, atol=1e-6)
    scene.e._pair_separator.separate_cached.assert_called_once()


@pytest.mark.parametrize(
    "changes",
    [
        {"num_speakers": 1},
        {"num_speakers": 3},
        {"speaker_count_mode": "threshold"},
        {"identity_review": "on", "auto_download": True},
        {"identity_review": "off"},
        {"enable_blind_speaker_separation": False},
        {"enable_diarization": False},
        {"enable_music_separation": False},
        {"enable_blind_speaker_discovery": False},
        {"enforce_extraction_consistency": False},
        {"single": "speech"},
        {"continuous_sepformer_stems": True},
        "gallery",
        "missing_gallery",
        "no_identity",
        "no_pair_model",
    ],
)
def test_explicit_pair_preserves_skipped_routes(scene, changes):
    read = _explicit_readers(scene)
    e = scene.e
    if changes == "gallery":
        e._gallery = object()
    elif changes == "missing_gallery":
        e._gallery_warning = "missing"
    elif changes == "no_identity":
        e._review_embedders = None
        e._has_identity_models = lambda: False
    elif changes == "no_pair_model":
        e._pair_separator = None
    else:
        e.config = replace(e.config, **changes)
    assert scene.run() is None
    read.assert_not_called()
    if e._pair_separator:
        e._pair_separator.separate_cached.assert_not_called()


@pytest.mark.parametrize(
    "bad", ["no", "edge", "grid", "hop", "mask", "one", "swap", "third", "error"]
)
def test_second_offset_is_mandatory_for_explicit_pair(scene, bad):
    def change(reading):
        labels, centers, hop = reading
        if bad == "no":
            return None
        if bad == "edge":
            return labels[:, 1:], centers[1:], hop
        if bad == "grid":
            return labels, centers + 1, hop
        if bad == "hop":
            return labels, centers, 0.020
        if bad == "mask":
            return np.ma.asarray(labels), centers, hop
        if bad == "one":
            labels[0, :, 1] = 0
        if bad == "swap":
            labels[0, 88, 1:] = (0, 1)
        if bad == "third":
            labels[2, 30, 1] = 1
        if bad == "error":
            raise RuntimeError("offline model error")
        return labels, centers, hop

    before = scene.tracks[0].audio.copy()
    read = _explicit_readers(scene, change=change)
    assert scene.run() is None
    assert read.call_count == 2
    np.testing.assert_array_equal(scene.tracks[0].audio, before)


def test_masked_pair_estimates_do_not_support_a_second_speaker(scene):
    read = _explicit_readers(scene)
    scene.e._pair_separator.separate_cached = lambda _: np.ma.asarray(scene.images)
    assert scene.run() is None
    read.assert_not_called()


@pytest.mark.parametrize("failure", [PermissionError, OSError])
def test_auto_identity_cannot_stat_optional_model(scene, tmp_path, monkeypatch, failure):
    from pathlib import Path

    from bvr.models import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL

    read = _explicit_readers(scene)
    e = scene.e
    e.models = SimpleNamespace(campplus=tmp_path / "campplus.onnx")
    e._review_embedders = None
    first = tmp_path / ERES2NET_BASE_MODEL.filename
    blocked = tmp_path / WESPEAKER_EN_R34_LM_MODEL.filename
    original = Path.is_file

    def is_file(p):
        if p == blocked:
            raise failure("cache inaccessible")
        return p == first or original(p)

    monkeypatch.setattr(Path, "is_file", is_file)
    assert scene.run() is None
    read.assert_not_called()
    assert e._identity_models() == (None, {"status": "missing_cached_models"})
    e.config = replace(e.config, identity_review="on")
    with pytest.raises(failure):
        e._has_identity_models()
