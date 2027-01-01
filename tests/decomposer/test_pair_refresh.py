"""旧双轨方向和新增语音的独立性都要在最终波形上成立。"""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer import mono_consensus, pair_refresh
from bvr.decomposer.types import _SpeechCandidate

RATE = 16_000


def _track(y, i, origin):
    return _SpeechCandidate(
        audio=y,
        clips=((0.0, len(y) / RATE, 0.9),),
        embedding=np.eye(2, dtype="f")[i],
        confidence=0.9,
        origins=(origin,),
    )


@pytest.fixture
def scene(monkeypatch):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(auto_download=False)
    engine._engine_config = EngineConfig()
    engine._gallery = engine._gallery_warning = None
    engine._pending_speech_bus = engine._music_first_state = None
    engine._diarizer = engine._semantic = engine._blind_separator = object()
    a, b = np.random.default_rng(732).normal(0, 0.05, (2, 4 * RATE)).astype("f")
    # 短语两侧留出真实停顿，避免硬切随机信号制造人工的爆破音。
    for boundary in (24_000, 32_000):
        a[boundary - 240 : boundary + 240] = 0
    first = a.copy()
    first[24_000:32_000] = 0
    old = [_track(first, 0, pair_refresh._BLIND), _track(b, 1, pair_refresh._BLIND)]
    old[0].clips = ((0, 1.5, 0.9), (2, 4, 0.9))
    # 分离器各次输出的槽位顺序可以交换。
    new = [_track(b.copy(), 1, pair_refresh.ORIGIN), _track(a, 0, pair_refresh.ORIGIN)]
    engine._pair_separator = Mock()
    engine._pair_separator.separate_cached.side_effect = lambda wave: (
        np.stack([b, a])
        if np.array_equal(wave, a + b)
        else np.stack([np.zeros_like(wave), wave])
    )
    engine._wideband = Mock()
    engine._wideband.separate_cached.return_value = np.stack([a, np.zeros_like(a), b])
    engine._embed_track = Mock(return_value=np.array([1, 0], dtype="f"))
    engine._speech_probability = Mock(return_value=0.95)
    monkeypatch.setattr(pair_refresh, "contains_two_voices", lambda *_: False)
    monkeypatch.setattr(pair_refresh, "consistent_role", lambda *_: True)
    monkeypatch.setattr(pair_refresh, "confirms_activity", Mock(return_value=True))
    monkeypatch.setattr(pair_refresh, "independent_dialogue", Mock(return_value=new))
    return engine, a + b, old, a - first


def test_refresh_checks_actual_output_and_retains_unchanged_speaker(scene):
    _, x, old, _ = scene
    tracks, rem = mono_consensus.recover_verified_pair(*scene)
    assert tracks[1].audio is old[1].audio
    assert not np.any(old[0].audio[24_000:32_000])
    assert np.any(tracks[0].audio[24_000:32_000])
    assert tracks[0].clips == ((0.0, 4.0, 0.95),)
    assert tracks[0].origins[-1] == "sepformer:corroborated_pair"
    assert scene[0]._embed_track.call_args.args[0] is tracks[0].audio
    assert pair_refresh.confirms_activity.call_count == 2
    scene[0]._pair_separator.separate.assert_not_called()
    scene[0]._wideband.separate.assert_not_called()
    np.testing.assert_allclose(tracks[0].audio + tracks[1].audio + rem, x, atol=1e-7)
    call = pair_refresh.confirms_activity.call_args
    assert call.kwargs == {"strict": True}
    assert call.args[2][1] is old[1].audio and call.args[3] is tracks


@pytest.mark.parametrize(
    "config",
    [
        {"num_speakers": 2},
        {"max_speakers": 2},
        {"speaker_count_mode": "threshold"},
        {"enable_diarization": False},
        {"enable_target_extraction": False},
        {"enable_blind_speaker_separation": False},
        {"enable_blind_speaker_discovery": False},
        {"enable_crosstalk_gating": False},
        {"enforce_extraction_consistency": False},
        {"identity_review": "off"},
        {"identity_review": "on"},
        {"single": "remix"},
        {"single": "vocal"},
    ],
)
def test_unrelated_modes_do_not_invoke_more_models(scene, config):
    e = scene[0]
    e.config = replace(e.config, **config)
    assert mono_consensus.recover_verified_pair(*scene) is None
    pair_refresh.independent_dialogue.assert_not_called()


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("_gallery", object()),
        ("_gallery_warning", "unreadable"),
        ("_pending_speech_bus", object()),
        ("_music_first_state", object()),
        ("_diarizer", None),
        ("_semantic", None),
        ("_blind_separator", None),
        ("_pair_separator", None),
        ("_wideband", None),
    ],
)
def test_missing_evidence_or_another_route_prevents_retry(scene, attribute, value):
    setattr(scene[0], attribute, value)
    assert mono_consensus.recover_verified_pair(*scene) is None
    pair_refresh.independent_dialogue.assert_not_called()


@pytest.mark.parametrize(
    "case", ["opposite", "tiny", "third", "named", "ambiguous", "other"]
)
def test_reject_stale_residual_or_unsupported_tracks_before_inference(
    scene, monkeypatch, case
):
    e, x, old, res = scene
    if case == "opposite":
        res = -res  # 同样的总能量，但绝非现有两条语音的余量。
    elif case == "tiny":
        res *= 0.1
        x = old[0].audio + old[1].audio + res
    elif case == "third":
        monkeypatch.setattr(pair_refresh, "contains_two_voices", lambda *_: True)
    elif case == "named":
        old[0].speaker_id = "known"
    elif case == "ambiguous":
        old[1].identity_ambiguous = True
    else:
        old[0].origins = ("voxlock",)
    assert mono_consensus.recover_verified_pair(e, x, old, res) is None
    pair_refresh.independent_dialogue.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "identity",
        "label",
        "short",
        "trim",
        "swap",
        "extra",
        "nan",
        "masked",
        "activity",
        "error",
    ],
)
def test_low_residual_cannot_override_each_speakers_local_evidence(scene, case):
    proposal = pair_refresh.independent_dialogue
    new = proposal.return_value
    if case == "identity":
        new[1].embedding = new[0].embedding
    elif case == "label":
        new[1].speaker_id = "new-name"
    elif case in ("short", "swap"):
        # 波形之和没变，只有一小段被移至另一条轨。
        region = slice(4000, 4160 if case == "short" else 12000)
        new[0].audio[region] += new[1].audio[region]
        new[1].audio[region] = 0
    elif case == "trim":
        new[1].clips = ((0.0, 3.85, 0.9),)
    elif case == "extra":
        new.append(new[-1])
    elif case == "nan":
        new[1].confidence = np.nan
    elif case == "masked":
        new[1].audio = np.ma.array(new[1].audio)
    elif case == "activity":
        pair_refresh.confirms_activity.return_value = False
    else:
        proposal.side_effect = RuntimeError("optional separation failed")
    assert mono_consensus.recover_verified_pair(*scene) is None


def test_quiet_phrase_needs_evidence_on_both_original_and_new_peer():
    x = np.zeros(3 * RATE + 73, dtype="f")
    x[1000:9000] = 0.2
    x[-1600:] = 0.005
    y = x.copy()
    y[-1600:] = 0
    peer = np.zeros_like(x)
    peer[-1600:] = 0.05
    last = np.roll(peer, 4800)
    check = pair_refresh._keeps_soft_words
    assert not check(x, y, last, peer, RATE)
    assert not check(x, y, peer, last, RATE)
    assert not check(x, y, peer, -peer, RATE)
    assert check(x, y, peer, peer.copy(), RATE)
    x[-1600:] = 0.03
    assert not check(x, y, peer, peer, RATE)


def test_partial_extension_never_rewrites_the_other_speaker(scene):
    engine, _, old, _ = scene
    other, proposed = pair_refresh.independent_dialogue.return_value
    whole = proposed.audio.copy()
    whole[7_680:8_320] = 0
    proposed.audio = whole
    prior = whole.copy()
    prior[:8_000] = 0
    old[0] = replace(old[0], audio=prior, clips=((0.5, 4.0, 0.9),))
    # 两条原提案都更换了选区，只有第一人的句首有充分的补音证据。
    other.origins = (*other.origins, mono_consensus.EDGE_ORIGIN)
    proposed.origins = other.origins
    other.audio = other.audio * 1.005
    x = whole + old[1].audio
    rem = whole - prior
    engine._pair_separator.separate_cached.side_effect = lambda wave: (
        np.stack([old[1].audio, whole])
        if np.array_equal(wave, x)
        else np.stack([np.zeros_like(wave), wave])
    )
    engine._wideband.separate_cached.return_value = np.stack(
        [old[1].audio, whole, np.zeros_like(whole)]
    )
    all_old = [c.audio.copy() for c in old]
    result, tail = mono_consensus.recover_verified_pair(engine, x, old, rem)
    assert result[1] is old[1]
    assert result[0].origins[-1] == pair_refresh.PARTIAL_ORIGIN
    assert result[0].clips == ((0.0, 4.0, 0.95),)
    assert np.any(result[0].audio[:8000])
    for target, original in zip(result, all_old, strict=True):
        np.testing.assert_array_equal(original[8000:], target.audio[8000:])
    np.testing.assert_array_equal(tail[8000:], rem[8000:])
    np.testing.assert_allclose(result[0].audio + result[1].audio + tail, x, atol=1e-7)
    for c, original in zip(old, all_old, strict=True):
        np.testing.assert_array_equal(c.audio, original)


@pytest.mark.parametrize(
    "fault",
    [
        "gain",
        "nan",
        "opposite",
        "stale",
        "model",
        "no_voice",
        "bad_role",
        "unclaimed",
        "other_source",
        "second_pass",
    ],
)
def test_only_final_audio_can_prove_the_repair(scene, monkeypatch, fault):
    engine, x, old, _ = scene
    witnesses = engine._pair_separator
    if fault == "gain":
        engine._wideband.separate_cached.return_value *= 0.8
    elif fault == "nan":
        engine._wideband.separate_cached.return_value[0, 0] = np.nan
    elif fault == "opposite":
        engine._embed_track.return_value = np.array([0.0, 1.0])
    elif fault == "stale":
        engine._embed_track.return_value = np.array([1.0, 0.0, 0.0])
    elif fault == "model":
        engine._wideband.separate_cached.side_effect = OSError("offline")
    elif fault == "no_voice":
        engine._embed_track.return_value = np.zeros(2)
    elif fault == "bad_role":
        engine._speech_probability.return_value = 0.0
    elif fault == "unclaimed":
        monkeypatch.setattr(pair_refresh, "confirms_extensions", lambda *a, **kw: False)
    elif fault == "other_source":
        initial = witnesses.separate_cached.side_effect

        def switch(y):
            if np.array_equal(y, x):
                return initial(y)
            h = np.zeros_like(y)
            h[25_400:25_720] = y[25_400:25_720]
            return np.stack([y - h, h])

        witnesses.separate_cached.side_effect = switch
    else:
        pair_refresh.confirms_activity.side_effect = [True, False]
    assert mono_consensus.recover_verified_pair(*scene) is None
    assert not np.any(old[0].audio[24000:32000])
    witnesses.separate.assert_not_called()
