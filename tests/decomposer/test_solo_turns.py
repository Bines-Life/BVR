from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer import solo_turns
from bvr.decomposer.echo_filter import EchoPath
from bvr.decomposer.solo_turns import (
    ECHO_TURN_ORIGIN,
    ORIGIN,
    group_turns,
    separate_solo_turns,
    speech_turns,
)
from bvr.vad import SpeechSegment

RATE = 16000


def test_similar_voices_each_return_to_their_own_group():
    # 两人共享明显的音色分量，每人各说两次，最后一小段属于第二人。
    a, b = np.array([0.72, 0.69, 0.0]), np.array([0.72, 0.0, 0.69])
    short = np.array([0.3, 0.0, 0.6])
    rows = np.repeat(np.stack([a, b, a, b, short])[:, None, :], 2, axis=1)
    np.testing.assert_array_equal(
        group_turns(rows, np.array([2, 2, 2, 2, 0.5])), [0, 1, 0, 1, 1]
    )
    # 一个模型不能独自决定并轨。
    rows[:, 0] = a
    rows[:, 1] = np.eye(3)[[0, 1, 0, 1, 1]]
    np.testing.assert_array_equal(group_turns(rows, np.ones(5) * 2), [0, 1, 0, 1, 1])
    rows[0, 0] = np.nan
    assert group_turns(rows, np.ones(5)) is None


def test_energy_pause_can_split_one_vad_segment_but_ignores_brief_dips():
    x = np.full(3 * RATE, 0.1, np.float32)
    x[1500:1750] = 0
    x[RATE : RATE + RATE // 10] = 0
    assert speech_turns(x, [SpeechSegment(0, len(x))], RATE) == [
        (0, RATE),
        (RATE + RATE // 10, len(x)),
    ]
    assert not speech_turns(x * 0, [SpeechSegment(0, len(x))], RATE)


def _engine():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False, single="speech")
    engine.models = SimpleNamespace()
    engine._gallery = None
    engine._gallery_warning = ""
    engine._semantic = None
    engine._segmenter = SimpleNamespace(
        segments=lambda x, _: [SpeechSegment(0, len(x))]
    )
    engine._diarizer = SimpleNamespace(
        local_activity=lambda layers, _: (
            np.ones((len(layers), 10, 1)),
            np.arange(10),
            0.02,
        )
    )

    def embed(x, _):
        return np.eye(2)[int(np.std(np.diff(x)) > 0.04)]

    engine._review_embedders = [SimpleNamespace(embed=embed)] * 2
    engine._embed_track = lambda x, _: embed(x, RATE)
    return engine


def _dialogue():
    t = np.arange(RATE * 2) / RATE
    a, b = [np.sin(2 * np.pi * t * hz) * 0.1 for hz in (180, 2100)]
    return np.concatenate(
        [p for y in (a, b, a, b) for p in (y, np.zeros(2000))]
    ).astype("float32")


def test_exclusive_clips_and_background_sum_without_blind_separation():
    engine, x = _engine(), _dialogue()
    result = separate_solo_turns(engine, x)
    assert result is not None
    (a, b), bg = result
    assert [len(a.clips), len(b.clips)] == [2, 2]
    assert a.origins == b.origins == (ORIGIN,)
    assert not np.any(a.audio * b.audio)
    assert np.all(a.audio[RATE * 2 : RATE * 4] == 0)
    assert np.all(b.audio[: RATE * 2] == 0)
    np.testing.assert_allclose(a.audio + b.audio + bg, x, atol=2e-7)
    engine.config = replace(engine.config, max_speakers=1)
    assert separate_solo_turns(engine, x) is None


@pytest.mark.parametrize(
    "fixed",
    [
        {"num_speakers": 2},
        # 基础配置采用 speech 模式，切换至 vocal 时要同时恢复音乐分离。
        {"single": "vocal", "enable_music_separation": True},
        {"identity_review": "off"},
        {"continuous_sepformer_stems": True},
        {"enable_diarization": False},
    ],
)
def test_explicit_constraints_keep_existing_route(fixed):
    engine = _engine()
    engine.config = replace(engine.config, **fixed)
    assert separate_solo_turns(engine, _dialogue()) is None


def test_second_offset_overlap_or_missing_evidence_vetoes_turn_slicing():
    engine = _engine()
    engine._diarizer.local_activity = lambda _, offset: (
        np.ones((1, 10, 2 if offset else 1)),
        np.arange(10),
        0.02,
    )
    assert separate_solo_turns(engine, _dialogue()) is None
    engine._diarizer.local_activity = lambda *_: None
    assert separate_solo_turns(engine, _dialogue()) is None


def test_single_utterance_needs_positive_activity_and_agreement_across_halves():
    engine, x = _engine(), _dialogue()
    a, b = x[: 2 * RATE], x[2 * RATE + 2000 : 4 * RATE + 2000]
    assert separate_solo_turns(engine, np.concatenate((a, b))) is None
    a = np.pad(a, 2000)
    result = separate_solo_turns(engine, a)
    assert result is not None and len(result[0]) == 1
    engine._diarizer.local_activity = lambda *_: (
        np.zeros((1, 10, 1)),
        np.arange(10),
        0.02,
    )
    assert separate_solo_turns(engine, a) is None
    assert separate_solo_turns(engine, x) is None


def test_denoising_does_not_erase_identity_evidence_from_the_input():
    engine, x = _engine(), _dialogue()
    # 增强器将两人的音色拉得完全一致。相同边界的原音仍然可区分两人。
    cleaned = np.tile(x[: 2 * RATE + 2000], 4)
    result = separate_solo_turns(engine, cleaned, original=x)
    assert result is not None
    (a, b), bg = result
    assert len(a.clips) == len(b.clips) == 2
    np.testing.assert_allclose(a.audio + b.audio + bg, cleaned, atol=2e-7)


def test_denoising_cannot_hide_repeated_overlap_in_the_raw_recording():
    engine, x = _engine(), _dialogue()

    def activity(signals, offset):
        assert len(signals) == 2
        labels = np.ones((2, 10, 2))
        labels[0, :, 1] = 0
        return labels, np.arange(10), 0.02

    engine._diarizer.local_activity = activity
    assert separate_solo_turns(engine, x, original=x * 1.1) is None


@pytest.fixture
def reflected(monkeypatch):
    engine = _engine()
    dry = _dialogue()
    path = EchoPath(((1024, 0.35),))
    # 留出独立的衰减区和深停顿，分开两条不同的声纹模板。
    wet = np.concatenate(
        [path.apply(np.pad(part, (0, 4000))) for part in np.split(dry, 4)]
    )

    def activity(signals, offset):
        slots = 2 if len(signals[0]) > 3 * RATE else 1
        return np.ones((1, 150, slots)), np.arange(150) * 160, 0.01

    engine._diarizer.local_activity = activity
    engine._blind_separator = SimpleNamespace(
        separate=lambda z: (z.copy(), np.zeros_like(z), np.zeros_like(z))
    )
    monkeypatch.setattr(solo_turns, "estimate_echo", lambda z, rate: path)
    return engine, wet


def test_verified_reflections_keep_wet_audio_and_repeated_turns(reflected):
    engine, wet = reflected
    result = separate_solo_turns(engine, wet)
    assert result is not None
    (a, b), residual = result
    assert a.origins == b.origins == (ORIGIN, ECHO_TURN_ORIGIN)
    assert [len(t.clips) for t in (a, b)] == [2, 2]
    assert not np.any(a.audio * b.audio)
    np.testing.assert_allclose(a.audio + b.audio + residual, wet, atol=1e-7)
    # 原信号停止后仍可听到本人的反射，去反射只用于检查身份。
    np.testing.assert_allclose(
        a.audio[2 * RATE : 2 * RATE + 900], wet[2 * RATE : 2 * RATE + 900], atol=1e-7
    )
    assert np.linalg.norm(a.audio[2 * RATE : 2 * RATE + 900]) > 0.1


@pytest.mark.parametrize(
    "reason",
    [
        "no path",
        "missing views",
        "overlap",
        "unexplained",
        "shifted overlap",
        "conflicting voices",
        "filtered",
        "no blind",
        "fixed count",
        "gallery",
        "low energy",
    ],
)
def test_reflection_evidence_is_required_for_every_turn(reflected, reason, monkeypatch):
    engine, wet = reflected
    if reason == "no path":
        monkeypatch.setattr(solo_turns, "estimate_echo", lambda z, rate: None)
    if reason == "missing views":
        engine._blind_separator = None
    if reason == "overlap":
        engine._diarizer.local_activity = lambda *args: (
            np.ones((1, 150, 2)),
            np.arange(150) * 160,
            0.01,
        )
    if reason == "unexplained":
        engine._blind_separator.separate = lambda z: (np.zeros_like(z),) * 3
    if reason == "shifted overlap":

        def views(engine, z):
            other = np.random.default_rng(19).normal(0, 0.03, len(z))
            quiet = np.zeros_like(z)
            alone = np.stack([z, quiet, quiet])
            return [alone, alone, np.stack([z - other, other, quiet])]

        monkeypatch.setattr(solo_turns, "separation_views", views)
    if reason == "conflicting voices":
        # 去反射后每一段都变成同一个声纹，与原录音不一致。
        def wrong(y):
            return (np.sin(np.arange(len(y)) * 0.1) * 0.1).astype("float32")

        monkeypatch.setattr(
            solo_turns, "estimate_echo", lambda *args: SimpleNamespace(invert=wrong)
        )
    if reason == "no blind":
        engine.config = replace(engine.config, enable_blind_speaker_separation=False)
    if reason == "fixed count":
        engine.config = replace(engine.config, num_speakers=2)
    if reason == "gallery":
        engine._gallery_warning = "unavailable"
    if reason == "low energy":
        wet = np.zeros_like(wet)
    original = wet.copy() if reason == "filtered" else None
    assert separate_solo_turns(engine, wet, original=original) is None


@pytest.mark.parametrize(
    "invalid", ["none", "nan", "empty", "no activity", "bad hop", "invalid rank"]
)
def test_invalid_mixture_reading_does_not_trigger_reflection_analysis(
    reflected, monkeypatch, invalid
):
    engine, wet = reflected
    original = engine._diarizer.local_activity

    def read(signals, offset):
        if len(signals[0]) < 3 * RATE:
            return original(signals, offset)
        if invalid == "none":
            return None
        labels = np.ones((1, 120, 2))
        if invalid == "nan":
            labels[0, 0, 0] = np.nan
        if invalid == "empty":
            labels = labels[:, :0]
        if invalid == "no activity":
            labels.fill(0)
        if invalid == "invalid rank":
            labels = labels[0]
        return labels, np.arange(120), (np.nan if invalid == "bad hop" else 0.01)

    engine._diarizer.local_activity = read
    monkeypatch.setattr(
        solo_turns,
        "estimate_echo",
        lambda *args: pytest.fail("invalid observations must not enable echo recovery"),
    )
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize(
    "invalid", [None, (), (None, None, None), np.array(0), np.ones((3, 10))]
)
def test_unavailable_separation_does_not_verify_single_speaker(reflected, invalid):
    engine, wet = reflected
    engine._blind_separator.separate = lambda z: invalid
    assert separate_solo_turns(engine, wet) is None


def test_short_quiet_concurrent_speaker_can_veto_a_whole_turn(reflected, monkeypatch):
    engine, _ = reflected
    strong, weak = np.random.default_rng(806).normal(0, 0.05, (2, 4 * RATE))
    weak[3000:] = 0
    weak *= 0.19
    assert np.linalg.norm(weak) < 0.08 * np.linalg.norm(strong)
    views = [
        np.roll(np.stack([strong, weak, np.zeros_like(weak)]), k, axis=0)
        for k in range(3)
    ]
    monkeypatch.setattr(solo_turns, "separation_views", lambda *args: views)
    # 整段平均与 320 ms 重叠门槛都会漏掉这个插话。三个视图的同帧证据一致。
    assert not solo_turns._no_concurrent_image(engine, strong + weak)


@pytest.fixture
def verified_pair(reflected):
    engine, wet = reflected
    engine.config = replace(engine.config, num_speakers=2)
    engine._review_embedders = [
        SimpleNamespace(embed=m.embed) for m in engine._review_embedders
    ]

    def pair(signals, offset):
        size = len(signals[0])
        centers = np.arange(589) * 270 + 495 - offset
        centers = centers[(0 <= centers) & (centers < size)]
        labels = np.zeros((1, len(centers), 3), dtype=np.uint8)
        labels[0, :, : (2 if size > 3 * RATE else 1)] = 1
        return labels, centers, 270 / RATE

    engine._diarizer = SimpleNamespace(
        pair_activity=pair,
        local_activity=lambda *_: pytest.fail("fixed-count output is not evidence"),
    )
    return engine, wet


@pytest.mark.parametrize("limit", [2, 8])
def test_fixed_pair_requires_unconstrained_evidence_and_preserves_echo(
    verified_pair, limit
):
    engine, wet = verified_pair
    engine.config = replace(engine.config, max_speakers=limit)
    assert not solo_turns.can_group_turns(engine)
    assert solo_turns.can_group_turns(engine, explicit_pair=True)
    (a, b), residual = separate_solo_turns(engine, wet)
    assert a.origins == b.origins == (ORIGIN, ECHO_TURN_ORIGIN)
    assert [len(a.clips), len(b.clips)] == [2, 2]
    assert not np.any(a.audio * b.audio)
    np.testing.assert_allclose(a.audio + b.audio + residual, wet, atol=1e-7)
    np.testing.assert_array_equal(
        a.audio[2 * RATE : 2 * RATE + 900], wet[2 * RATE : 2 * RATE + 900]
    )


@pytest.mark.parametrize(
    "cfg",
    [
        {"num_speakers": 1},
        {"num_speakers": 3},
        {"identity_review": "off"},
        {"identity_review": "on", "auto_download": True},
        {"speaker_count_mode": "threshold"},
        {"gallery_guided": True},
        {"enable_target_extraction": False},
        {"enable_blind_speaker_separation": False},
        {"enable_diarization": False},
        {"enable_blind_speaker_discovery": False},
        {"continuous_sepformer_stems": True},
        {"cinematic_vocals": True},
        {"recover_dialogue_gaps": True},
        {"refine_crowded_speech": True},
        {"legacy_raw_context": True},
    ],
)
def test_pair_opt_in_never_enables_other_modes(verified_pair, cfg):
    engine, wet = verified_pair
    engine.config = replace(engine.config, **cfg)
    engine._segmenter.segments = lambda *_: pytest.fail("unexpected VAD")
    engine._identity_models = lambda: pytest.fail("unexpected model access")
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize(
    "reason",
    [
        "long",
        "short",
        "gallery",
        "missing-gallery",
        "no-models",
        "cleaned",
        "no-blind",
        "no-activity",
    ],
)
def test_pair_can_decline_before_scanning_or_loading_models(verified_pair, reason):
    engine, wet = verified_pair
    if reason == "long":
        wet = np.zeros(64 * RATE + 1, np.float32)
    if reason == "short":
        wet = wet[: 4 * RATE - 1]
    if reason == "gallery":
        engine._gallery = object()
    if reason == "missing-gallery":
        engine._gallery_warning = "unavailable"
    if reason == "no-models":
        engine._has_identity_models = lambda: False
    if reason == "no-blind":
        engine._blind_separator = None
    if reason == "no-activity":
        del engine._diarizer.pair_activity
    engine._segmenter.segments = lambda *_: pytest.fail("unexpected VAD")
    engine._identity_models = lambda: pytest.fail("unexpected model access")
    assert (
        separate_solo_turns(engine, wet, original=wet if reason == "cleaned" else None)
        is None
    )


@pytest.mark.parametrize(
    "reason",
    [
        "none",
        "last",
        "shift",
        "short",
        "hidden",
        "silence",
        "weak",
        "disjoint",
        "switch",
        "no-overlap",
    ],
)
def test_pair_checks_every_original_and_dry_window(verified_pair, reason):
    engine, wet = verified_pair
    read = engine._diarizer.pair_activity

    def faulty(signals, offset):
        labels, centers, hop = read(signals, offset)
        length = len(signals[0])
        if reason == "no-overlap":
            labels[:, :, 1:] = 0
        if reason == "last" and offset and 3 * RATE < length < 8 * RATE:
            return None
        if reason == "disjoint" and length < 3 * RATE:
            # 两个网格各有六成活动，但共同有声时段只有两成。
            fifth = len(centers) // 5
            if offset:
                labels[:, : 2 * fifth, :] = 0
            else:
                labels[:, -2 * fifth :, :] = 0
        if offset and length < 3 * RATE:
            if reason == "none":
                return None
            if reason == "shift":
                centers += 1
            if reason == "short":
                return labels[:, :-1], centers[:-1], hop
            if reason == "hidden":
                labels[:, 0, 1] = 1
            if reason == "silence":
                labels.fill(0)
            if reason == "weak":
                labels[:, 1:, :] = 0
            if reason == "switch":
                labels[:, -1, :] = [0, 1, 0]
        return labels, centers, hop

    engine._diarizer.pair_activity = faulty
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize("count", [1, 2, 3])
def test_pair_rejects_unknown_or_conflicting_models(verified_pair, count):
    engine, wet = verified_pair
    models = engine._review_embedders
    engine._review_embedders = [models[0]] + [
        SimpleNamespace(embed=lambda *_: np.ones(2)) for _ in range(count - 1)
    ]
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize("labels", [[0, 0, 0, 0], [0, 1, 2, 1]])
def test_fixed_pair_needs_exactly_two_people_in_the_unconstrained_groups(
    verified_pair, monkeypatch, labels
):
    engine, wet = verified_pair
    monkeypatch.setattr(solo_turns, "group_turns", lambda *_: np.array(labels))
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize("fault", ["duplicate", "missing", "wet-only", "dry-only"])
def test_both_models_must_confirm_wet_and_dry_identities(verified_pair, fault):
    engine, wet = verified_pair
    models = engine._review_embedders
    if fault == "duplicate":
        models[1] = models[0]
    elif fault == "missing":
        models[1] = None
    else:
        embed = models[1].embed

        def disputed(x, rate):
            # 原轮约 2 秒，半轮约 1 秒。任一视角中第二套模型给出反向身份。
            v = embed(x, rate)
            return v[::-1] if (len(x) > 1.5 * RATE) == (fault == "wet-only") else v

        models[1].embed = disputed
    assert separate_solo_turns(engine, wet) is None


def test_pair_never_downloads_missing_or_damaged_review_models(
    verified_pair, tmp_path, monkeypatch
):
    from bvr.decomposer import service
    from bvr.errors import ModelError
    from bvr.models import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL

    engine, wet = verified_pair
    engine.config = replace(engine.config, auto_download=True)
    engine.models = SimpleNamespace(campplus=tmp_path / "campplus")
    engine._review_embedders = None
    requests = []

    def unavailable(*args, **kwargs):
        requests.append(kwargs["download"])
        raise ModelError("damaged")

    monkeypatch.setattr(service, "ensure_models", unavailable)
    assert separate_solo_turns(engine, wet) is None
    assert requests == []
    for asset in (ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL):
        (tmp_path / asset.filename).write_bytes(b"broken")
    assert separate_solo_turns(engine, wet) is None
    assert requests == [False]


def test_fixed_pair_rejects_short_but_strong_three_view_interruption(
    verified_pair, monkeypatch
):
    engine, _ = verified_pair
    a, b = np.random.default_rng(721).normal(0, 0.05, (2, 4 * RATE))
    b[640:] = 0
    b *= 0.25
    views = [
        np.roll(np.stack([a, b, np.zeros_like(b)]), shift, axis=0) for shift in range(3)
    ]
    monkeypatch.setattr(solo_turns, "separation_views", lambda *_: views)
    assert not solo_turns._no_concurrent_image(engine, a + b)
    # 原有自动路径仍要求至少三个共同帧。
    engine.config = replace(engine.config, num_speakers=-1)
    assert solo_turns._no_concurrent_image(engine, a + b)


def test_one_wet_model_can_veto_even_when_joint_grouping_and_halves_agree(
    verified_pair,
):
    engine, wet = verified_pair
    # 单次发言的两条原声语音，第一模型独立认为是同人，联合分组仍是两人。
    # 去反射半轮按两人正常返回，与两人各自的原声也有足够余量。
    model = engine._review_embedders[0]
    embed = model.embed

    def similar_wet(x, rate):
        z = embed(x, rate)
        if len(x) > 1.5 * rate and z[1]:
            return np.array([0.5, np.sqrt(0.75)])
        return z

    pair = wet[: len(wet) // 2]
    assert separate_solo_turns(engine, pair) is not None
    model.embed = similar_wet
    assert separate_solo_turns(engine, pair) is None


@pytest.mark.parametrize("tail", [0, 1, 317, 639])
@pytest.mark.parametrize("frames", [1, 2, 3])
def test_fixed_pair_end_window_counts_overlapping_samples_once(
    verified_pair, monkeypatch, tail, frames
):
    engine, _ = verified_pair
    size = 640
    a, b = np.random.default_rng(2718).normal(0, 0.05, (2, 4 * RATE + tail))
    # 一个强插话必须在最后完整的 40ms 被检出。较轻的插话则仍需
    # 三个完整窗的共同覆盖，结尾回看时不能重复计算已覆盖的采样点。
    if frames == 1:
        b[:-size] = 0
        b *= 0.32
    else:
        a[:size] *= 5
        b[: -(size * frames + tail)] = 0
        b *= 0.2
    view = np.stack([a, b, np.zeros_like(a)])
    views = [np.roll(view, k, axis=0) for k in range(3)]
    monkeypatch.setattr(solo_turns, "separation_views", lambda *_: views)
    assert solo_turns._no_concurrent_image(engine, a + b) == (frames == 2)


@pytest.mark.parametrize("container", [True, False])
def test_fixed_pair_does_not_use_masked_separator_rows(verified_pair, container):
    engine, wet = verified_pair

    def separate(x):
        rows = [x, np.zeros_like(x), np.zeros_like(x)]
        if container:
            return np.ma.array(
                rows, mask=np.broadcast_to([True, False, False], (len(x), 3)).T
            )
        rows[0] = np.ma.array(x, mask=True)
        return rows

    engine._blind_separator.separate = separate
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize(
    "confidence", [np.nan, np.inf, -np.inf, 1.01, True, "1.0", np.ma.masked]
)
def test_fixed_pair_declines_invalid_confidence(verified_pair, confidence):
    engine, wet = verified_pair
    engine._speech_probability = lambda _: confidence
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize(
    "embedding",
    [
        None,
        np.zeros(2),
        np.array([np.nan, 1.0]),
        np.array([np.inf, 0.0]),
        np.ones(3),
        np.ones((1, 2)),
        np.ma.array([1.0, 2.0], mask=[0, 1]),
        np.array(["s", "t"]),
    ],
)
def test_fixed_pair_declines_invalid_final_vector(verified_pair, embedding):
    engine, wet = verified_pair
    engine._embedder = SimpleNamespace(dim=2)
    engine._embed_track = lambda *_: embedding
    assert separate_solo_turns(engine, wet) is None


@pytest.mark.parametrize("dbfs, minimum", [(-35, -40), (-48, -40), (-56, -60)])
@pytest.mark.parametrize("position", ["gap", "end"])
def test_fixed_pair_keeps_unassigned_brief_sounds_out_of_fallback_background(
    verified_pair, dbfs, minimum, position
):
    engine, wet = verified_pair
    engine.config = replace(engine.config, min_track_rms_dbfs=minimum)
    # VAD 忽略小于 80ms 的孤立语音。模拟 40ms 音节，整段能量比仍远低于 12%。
    start = round(2.18 * RATE) if position == "gap" else len(wet) - 640
    tone = np.sin(2 * np.pi * np.arange(640) * 700 / RATE)
    extra = 10 ** (dbfs / 20) * tone / np.std(tone)
    assert np.linalg.norm(extra) < 0.12 * np.linalg.norm(wet)
    wet[start : start + 640] = extra
    assert separate_solo_turns(engine, wet) is None


def test_unassigned_activity_checks_short_onset_on_speech_turn_clock():
    x = np.ones(5 * RATE, np.float32) * 0.1
    x[2 * RATE :] = 0
    # 一帧约为主讲的 -28 dB，若和相邻静音作 40 ms 均值就会低于 -30 dB。
    x[-160:] = 0.004
    assert solo_turns._unassigned_activity(x, [(0.0, 2.0)], RATE, -40)
