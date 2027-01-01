"""A fourth voice needs two independent mixed tracks and one protected anchor."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer import (
    activity_identity,
    four_challenge,
    four_dialogue,
    mono_consensus,
    trio_challenge,
)
from bvr.decomposer.independent_speech import ORIGIN
from bvr.decomposer.replacement_guards import BLIND
from bvr.decomposer.types import _SpeechCandidate

RATE = 16000


def _identity(wave):
    index = np.argmax(np.abs(np.fft.rfft(wave)))
    hz = round(index * RATE / len(wave))
    return np.eye(4, dtype="f")[round(hz / 100) - 2]


def _track(wave, origin):
    return _SpeechCandidate(
        wave, ((0, len(wave) / RATE, 0.95),), _identity(wave), 0.95, (origin,)
    )


def _activity(inputs, offset):
    centers = np.arange(495, 160000, 270) - offset
    centers = centers[(centers >= 0) & (centers < len(inputs[0]))]
    rows = np.zeros((len(inputs), len(centers), 3), bool)
    rows[:, :, 0] = True
    rows[0, :, 1] = rows[5:, :, 1] = True
    return rows, centers, 270 / RATE


@pytest.fixture
def scene(monkeypatch):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(fade_ms=0)
    engine._engine_config = EngineConfig()
    engine._gallery = engine._gallery_warning = None
    engine._music_first_state = engine._pending_speech_bus = None
    engine._diarizer = SimpleNamespace(local_activity=Mock(side_effect=_activity))
    engine._semantic = Mock()
    engine._semantic.probabilities.return_value = {"Speech": 0.95}
    engine._blind_separator = object()
    engine._pair_separator = SimpleNamespace(
        has_local_weights=True,
        separate_cached=Mock(side_effect=lambda y: np.stack([y, np.zeros_like(y)])),
    )
    engine._wideband = SimpleNamespace(has_local_weights=True)
    engine._analyze_candidate = _track
    engine._speech_probability = Mock(return_value=0.95)
    engine._embed_track = Mock(side_effect=lambda y, spans: _identity(y))
    monkeypatch.setattr(
        activity_identity, "_embed_engine_bounded", lambda e, y, r: _identity(y)
    )
    t = np.arange(3 * RATE) / RATE
    waves = np.array(
        [0.04 * np.sin(2 * np.pi * f * t) for f in (200, 300, 400, 500)], dtype="f"
    )
    a, b, c, d = waves
    # The fourth voice can be reconstructed perfectly from three stems only
    # because two of those stems alternate ownership of that voice.
    half = np.where(t < 1.5, d, 0).astype("f")
    current = [_track(w, ORIGIN) for w in (a, b + half, c + d - half)]
    old = [_track(v.audio * 0.5, BLIND) for v in current]
    x = waves.sum(0)
    remaining = x - sum(v.audio for v in old)
    monkeypatch.setattr(
        mono_consensus, "source_proposals", lambda *_a, **_k: [(current, None)]
    )
    monkeypatch.setattr(
        four_dialogue, "recursive_images", Mock(return_value=waves[[2, 3, 1, 0]])
    )
    return engine, x, old, remaining, current, waves


def test_first_accepted_trio_can_expose_a_fourth_person(scene):
    engine, x, old, remaining, _current, waves = scene
    result, rem = mono_consensus.recover_mono(engine, x, old, remaining)
    assert len(result) == 4
    assert result[0].origins == (
        four_dialogue.ORIGIN,
        "mono:pair_isolation_checked",
        "mono:protected_anchor",
    )
    assert all(
        c.origins == (four_dialogue.ORIGIN, "mono:pair_isolation_checked")
        for c in result[1:]
    )
    assert engine._pair_separator.separate_cached.call_count == 8
    rendered = engine._speech_rendered_tracks(result, 1.0, 3.0)
    assert len(rendered) == 4
    for track in rendered:
        assert {
            "convtasnet-libri2mix-16k",
            "convtasnet-libri3mix-16k",
            "sepformer-libri3mix",
        } <= set(track.models)
        assert not track.identity_review_eligible
        assert "mono:pair_isolation_checked" in track.notes[0]
    assert four_dialogue.recursive_images.call_args.kwargs == {"local_only": True}
    assert engine._diarizer.local_activity.call_count == 4
    np.testing.assert_array_equal(np.stack([v.audio for v in result]), waves)
    np.testing.assert_array_equal(rem, 0)
    for calls, c in zip(engine._embed_track.call_args_list, result, strict=True):
        assert calls.args[0] is c.audio


def test_guarded_trio_never_downloads_when_optional_model_is_missing(scene):
    engine, x, old, remaining, current, _ = scene
    engine._wideband.has_local_weights = False
    result, rem = mono_consensus.recover_mono(engine, x, old, remaining)
    four_dialogue.recursive_images.assert_not_called()
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, x - sum(c.audio for c in current))


@pytest.mark.parametrize(
    "cfg",
    [
        {"num_speakers": 3},
        {"max_speakers": 3},
        {"identity_review": "off"},
        {"single": "speech"},
        {"refine_crowded_speech": True},
        {"enable_diarization": False},
        {"enable_target_extraction": False},
        {"legacy_raw_context": True},
        {"enable_crosstalk_gating": False},
        {"continuous_sepformer_stems": True},
    ],
)
def test_config_bypass(scene, cfg):
    engine, x, old, remaining, current, _ = scene
    engine.config = replace(engine.config, **cfg)
    accepted = (current, x - sum(c.audio for c in current))
    assert (
        trio_challenge.challenge_trio(engine, x, old, remaining, current, accepted)
        is None
    )
    four_dialogue.recursive_images.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "same_norm",
        "unknown_origin",
        "missing_guide",
        "other_proposal",
        "retained",
        "gallery",
        "invalid_gallery",
        "snapshot",
        "mask",
        "confidence",
        "invalid_voice",
        "misaligned",
        "old_name",
        "accepted_name",
        "low_residual",
    ],
)
def test_ineligible_trio_never_calls_separator(scene, fault):
    e, x, old, rem, c, _ = scene
    accepted = c.copy()
    if fault == "same_norm":
        rem = -rem
    elif fault == "missing_guide":
        old[2] = None
    elif fault == "unknown_origin":
        old[2].origins = ("other",)
    elif fault == "other_proposal":
        c[1].origins = ("sepformer:activity_checked",)
    elif fault == "retained":
        for i in (0, 2):
            accepted[i] = replace(old[i], origins=(BLIND, "retained_consensus_guide"))
    elif fault == "gallery":
        e._gallery = object()
    elif fault == "invalid_gallery":
        e._gallery_warning = "not loaded"
    elif fault == "snapshot":
        e._gallery_snapshot = object()
    elif fault == "mask":
        c[0].audio = np.ma.array(c[0].audio)
    elif fault == "confidence":
        c[1].confidence = True
    elif fault == "invalid_voice":
        c[1].embedding = np.zeros(4)
    elif fault == "misaligned":
        c[1].embedding = np.ones(2)
    elif fault == "old_name":
        old[1].speaker_id = "A"
    elif fault == "accepted_name":
        c[0].display_name = "A"
    elif fault == "low_residual":
        old = [replace(w, audio=w.audio * 1.6) for w in old]
        rem = x - sum(w.audio for w in old)
    assert (
        trio_challenge.challenge_trio(
            e, x, old, rem, c, (accepted, x - sum(w.audio for w in accepted))
        )
        is None
    )
    four_dialogue.recursive_images.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "exception",
        "swap",
        "last_offset",
        "one_voice",
        "invalid_score",
        "invalid_tag",
        "bad_anchor",
    ],
)
def test_late_failure_keeps_the_exact_accepted_audio_and_order(
    scene, monkeypatch, fault
):
    e, x, old, remaining, current, _ = scene
    if fault == "exception":
        four_dialogue.recursive_images.side_effect = OSError()
    elif fault == "swap":
        e._embed_track.side_effect = lambda y, _: _identity(y)[::-1]
    elif fault == "last_offset":

        def reject(inputs, offset):
            return (
                _activity(inputs, offset)
                if e._diarizer.local_activity.call_count < 4
                else None
            )

        e._diarizer.local_activity.side_effect = reject
    elif fault == "one_voice":
        e._embed_track.side_effect = lambda y, _: np.array([1.0, 0.0, 0.0, 0.0])
    elif fault == "invalid_score":
        e._speech_probability.return_value = float("nan")
    elif fault == "invalid_tag":
        e._semantic.probabilities.return_value = {"Speech": 0.95, "Music": float("nan")}
    elif fault == "bad_anchor":
        monkeypatch.setattr(four_challenge, "protect_anchor", lambda *a, **kw: None)
    before = np.stack([w.audio for w in current])
    out, rem = mono_consensus.recover_mono(e, x, old, remaining)
    assert all(a is b for a, b in zip(out, current, strict=True))
    np.testing.assert_array_equal(np.stack([w.audio for w in out]), before)
    np.testing.assert_array_equal(rem, x - before.sum(0))


@pytest.mark.parametrize(
    "defect", ["one_owner", "iterated", "weak_both", "swapped", "same", "different"]
)
def test_a_fourth_source_must_belong_to_two_other_mixed_stems(scene, defect):
    _, _, _, _, current, waves = scene
    a, b, c, d = waves
    prior = np.stack([v.audio for v in current])
    assert four_challenge._anchor(prior, waves, RATE) == 0
    if defect == "one_owner":
        prior = np.stack([a, b + d, c])
    elif defect == "iterated":
        # A single 80 ms hint on either of two mixed stems is inconclusive.
        for i in range(2):
            s = slice(i * len(d) // 2, (i + 1) * len(d) // 2)
            shifted = np.roll(d[s], 16)
            shifted[:1280] = d[s][:1280]
            prior[i + 1, s] = waves[i + 1, s] + shifted
    elif defect == "weak_both":
        prior = np.stack([a, b + 0.2 * d, c + 0.2 * d])
    elif defect == "swapped":
        prior = prior[[0, 2, 1]]
    elif defect == "same":
        waves[3] = waves[2]
    elif defect == "different":
        prior[1] += 0.2 * c
    assert four_challenge._anchor(prior, waves, RATE) is None


def test_transfer_in_alternating_micro_turns_does_not_prove_overlap(scene):
    *_, waves = scene
    a, b = waves[:2].copy()
    alternate = (np.arange(len(a)) // 320) % 2
    a[alternate == 0] = 0
    b[alternate == 1] = 0
    assert not four_challenge._local_overlap(a + b, a, b, RATE)
    # Opposite DC offsets leave the complete mixture unchanged.
    assert not four_challenge._local_overlap(a + b, a + 0.005, b - 0.005, RATE)
    assert not four_challenge._local_overlap(a - b, a, b, RATE)
    assert not four_challenge._local_overlap(a + b, a, b * 0, RATE)


def test_losing_a_late_check_cannot_discard_the_accepted_stems(scene, monkeypatch):
    e, x, old, rem, current, _ = scene
    # The first proof is valid. Only the final (post-anchor) proof fails.
    anchor = Mock(side_effect=[0, None])
    monkeypatch.setattr(four_challenge, "_anchor", anchor)
    result, _ = mono_consensus.recover_mono(e, x, old, rem)
    assert anchor.call_count == 2
    assert all(a is b for a, b in zip(result, current, strict=True))


@pytest.mark.parametrize("which", ["candidate", "guide", "accepted"])
def test_do_not_trust_audio_outside_declared_spans(scene, which):
    e, x, old, rem, current, _ = scene
    accepted = current.copy()
    if which == "candidate":
        current[0].clips = ((1.0, 2.0, 0.9),)
    elif which == "guide":
        old[2].clips = ((1.0, 2.0, 0.9),)
    else:
        accepted[0] = replace(
            old[0],
            clips=((1.0, 2.0, 0.9),),
            origins=(BLIND, "retained_consensus_guide"),
        )
    output = (accepted, x - sum(c.audio for c in accepted))
    assert trio_challenge.challenge_trio(e, x, old, rem, current, output) is None
    four_dialogue.recursive_images.assert_not_called()


@pytest.mark.parametrize(
    "width,attenuation", [(20, 1.0), (40, 1.0), (120, 1.0), (320, 0.5), (600, 0.2)]
)
def test_reject_a_missing_word_even_if_the_rest_reconstructs(scene, width, attenuation):
    engine, _, _, _, current, original = scene
    proposed = original.copy()
    # An independent word belongs to B. D is silent then, while A and C are active.
    section = slice(round(2.1 * RATE), round(2.1 * RATE) + 16 * width)
    proposed[1, section] = proposed[3, section] = 0
    current[1].audio[section] = original[1, section] * attenuation
    current[2].audio[section] = original[2, section]
    x = sum(c.audio for c in current)
    old = [_track(c.audio * 0.5, BLIND) for c in current]
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    output, remaining = mono_consensus.recover_mono(engine, x, old, x * 0.5)
    assert len(output) == 3 and all(
        o is c for o, c in zip(output, current, strict=True)
    )
    np.testing.assert_array_equal(remaining, 0)


@pytest.mark.parametrize("n", [1, 16, 80])
def test_two_brief_clicks_cannot_imply_speaking_together(scene, n):
    *_, waves = scene
    b, d = waves[:2].copy()
    b[:RATE] = 0
    d[RATE:] = 0
    for at in (RATE // 5, 3 * RATE // 5):
        b[at : at + n] = d[at : at + n] = 0.16
    assert not four_challenge._local_overlap(b + d, b, d, RATE)


@pytest.mark.parametrize(
    "failure",
    ["absent", "incomplete", "empty", "nonfinite", "corrupt", "unavailable", "extra"],
)
def test_independent_pair_failure_keeps_three_and_never_downloads(scene, failure):
    engine, x, old, rem, candidates, _ = scene
    pair = engine._pair_separator

    def read(y):
        if failure == "corrupt":
            raise OSError("invalid local estimate")
        if failure == "empty":
            return None
        result = np.stack((y, y * 0))
        if failure == "nonfinite":
            result[:, len(y) // 3] = np.nan
        if failure == "incomplete":
            return result[:, :-1]
        if failure == "extra":
            # The offset changes the padded length. Align the same utterance in both views.
            start = round(0.8 * RATE) if len(y) > len(x) else 0
            split = slice(start + RATE, start + RATE + 1600)
            result[1, split] = 0.15 * y[split]
            result[0, split] -= result[1, split]
        return result

    pair.separate_cached.side_effect = read
    if failure == "absent":
        engine._pair_separator = None
    if failure == "unavailable":
        pair.has_local_weights = False
    tracks, remaining = mono_consensus.recover_mono(engine, x, old, rem)
    assert len(tracks) == 3 and all(
        c is o for c, o in zip(candidates, tracks, strict=True)
    )
    if failure in ("absent", "unavailable"):
        four_dialogue.recursive_images.assert_not_called()
    np.testing.assert_array_equal(remaining, x - sum(c.audio for c in candidates))


@pytest.mark.parametrize("gain", [-1.0, 0.0, 1e-6])
def test_isolated_old_phrase_cannot_be_lost_to_an_opposed_mix(scene, gain):
    engine, _, _, _, current, original = scene
    section = slice(33600, 37440)
    proposed = original.copy()
    proposed[:, section] = 0
    current[0].audio[section] = current[2].audio[section] = 0
    current[1].audio[section] *= 0.25
    x = sum(c.audio for c in current)
    x[section] *= gain
    # Barely positive correlation must not let a trace of noise certify the word.
    if gain > 0:
        proposed[1, section] = x[section]
    old = [_track(0.5 * c.audio, BLIND) for c in current]
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    result, rem = mono_consensus.recover_mono(
        engine, x, old, x - sum(c.audio for c in old)
    )
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, x - sum(c.audio for c in current))


@pytest.mark.parametrize("retained", [0.0, 1e-6, 0.13, 0.14, 0.25, 0.4])
@pytest.mark.parametrize("swap", [False, True])
def test_changing_the_owner_of_an_existing_syllable_is_not_coverage(
    scene, retained, swap
):
    engine, x, old, remaining, current, original = scene
    proposed = original.copy()
    # Smooth 10 ms transitions leave all samples in the mixture. The
    # independent pair model also returns each new stem as one clean voice.
    section = slice(33600, 34880)
    envelope = np.ones(1280, dtype="f")
    envelope[:160] = np.linspace(0, 1, 160)
    envelope[-160:] = envelope[:160][::-1]
    delta = original[1, section] - (original[2, section] if swap else 0)
    moved = delta * envelope * (1 - retained)
    proposed[1, section] -= moved
    proposed[2, section] += moved
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    result, rem = mono_consensus.recover_mono(engine, x, old, remaining)
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, x - sum(c.audio for c in current))


@pytest.mark.parametrize("share", [0.5, 0.6, 0.7])
@pytest.mark.parametrize("retained", [0.14, 0.25])
def test_shared_phrase_cannot_be_taken_by_an_unrelated_anchor(scene, share, retained):
    engine, _, _, _, current, original = scene
    section = slice(33600, 37440)
    phrase = 0.25 * original[1, section]
    current[0].audio[section] = 0
    current[1].audio[section] = share * phrase
    current[2].audio[section] = (1 - share) * phrase
    proposed = original.copy()
    proposed[0, section] = (1 - retained) * phrase
    proposed[3, section] = 0
    for i in (1, 2):
        proposed[i, section] = retained * current[i].audio[section]
    x = sum(c.audio for c in current)
    old = [_track(0.5 * c.audio, BLIND) for c in current]
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    result, rem = mono_consensus.recover_mono(engine, x, old, x * 0.5)
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, 0)


@pytest.mark.parametrize("hz", [300, 3890])
@pytest.mark.parametrize("keep", [0.0, 0.2, 0.4])
@pytest.mark.parametrize("relative", [0.0625, 0.5, 1.0])
@pytest.mark.parametrize("leaked", [0.0, 0.2])
def test_a_shared_loud_voice_cannot_mask_a_moved_word(
    scene, hz, keep, relative, leaked
):
    engine, _, _, _, current, original = scene
    section = slice(12800, 16640)
    proposed = original.copy()
    t = np.arange(3840) / RATE
    word = (0.04 * relative * np.sin(2 * np.pi * hz * t)).astype("f")
    current[1].audio[section] = word + original[3, section]
    # Keep the fourth person intact and move a word of B to C. The
    # overall mixture is unchanged, including in the smooth transitions.
    ramp = np.ones(len(t), dtype="f")
    ramp[:160] = np.linspace(0, 1, 160)
    ramp[-160:] = ramp[:160][::-1]
    # A pre-existing quiet copy on C must not conceal a switch in ownership.
    prior = word * leaked * ramp
    current[1].audio[section] -= prior
    current[2].audio[section] += prior
    moved = prior + (word - prior) * (1 - keep) * ramp
    proposed[1, section] = word - moved
    proposed[2, section] += moved
    x = sum(c.audio for c in current)
    np.testing.assert_allclose(proposed.sum(0), x, atol=1e-7)
    old = [_track(0.5 * c.audio, BLIND) for c in current]
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    result, rem = mono_consensus.recover_mono(engine, x, old, x * 0.5)
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, 0)


@pytest.mark.parametrize("ms", [40, 120])
@pytest.mark.parametrize("recipient", [0, 2])
def test_two_short_windows_cannot_reassign_a_shared_phrase(scene, ms, recipient):
    engine, _, _, _, current, original = scene
    section = slice(33600, 33600 + ms * 16)
    proposed = original.copy()
    ramp = np.ones(ms * 16, dtype="f")
    ramp[:160] = np.linspace(0, 1, 160)
    ramp[-160:] = ramp[:160][::-1]
    # C has a quiet copy of B. B should still keep at least half of its own
    # share. The missing sound must not move to A or C during D's next turn.
    phrase = original[1, section] * ramp
    current[1].audio[section] -= 0.25 * phrase
    current[2].audio[section] += 0.25 * phrase
    proposed[1, section] -= 0.7 * phrase
    proposed[recipient, section] += 0.7 * phrase
    x = sum(c.audio for c in current)
    old = [_track(0.5 * c.audio, BLIND) for c in current]
    np.testing.assert_allclose(proposed.sum(0), x, atol=1e-7)
    four_dialogue.recursive_images.return_value = proposed[[2, 3, 1, 0]]
    result, rem = mono_consensus.recover_mono(engine, x, old, x * 0.5)
    assert all(a is b for a, b in zip(result, current, strict=True))
    np.testing.assert_array_equal(rem, 0)


@pytest.mark.parametrize("interrupt", [None, 0, 1, 2, 7, 8])
def test_cached_review_reports_each_offset_without_swallowing_callback(
    scene, interrupt
):
    from bvr.progress import ProgressStage, ProgressTracker

    engine, x, old, remaining, _, waves = scene
    calls = engine._pair_separator.separate_cached
    events = []
    failure = RuntimeError("cancel review")

    def report(event):
        if event.busy:
            assert event.stage == "speech" and event.fraction == 0.82
            events.append(calls.call_count)
            if len(events) - 1 == interrupt:
                raise failure

    def recursive(*args, local_only, pulse):
        assert local_only
        pulse("recursive")
        return waves[[2, 3, 1, 0]]

    four_dialogue.recursive_images.side_effect = recursive
    engine._progress_tracker = ProgressTracker(
        report, [ProgressStage("speech", "x", 1)]
    )
    engine._progress_tracker.update("speech", 0.82)
    if interrupt is not None:
        with pytest.raises(RuntimeError) as raised:
            mono_consensus.recover_mono(engine, x, old, remaining)
        assert raised.value is failure
        assert calls.call_count == max(interrupt - 1, 0)
        return
    result, _ = mono_consensus.recover_mono(engine, x, old, remaining)
    np.testing.assert_array_equal(np.stack([c.audio for c in result]), waves)
    assert events == [0, *range(8)]
    assert calls.call_count == 8
