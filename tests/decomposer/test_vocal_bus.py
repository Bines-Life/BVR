"""Vocal-bus routing must explain speakers and both channels before replacing speech."""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.types import _SpeechCandidate
from bvr.decomposer.vocal_bus_evidence import (
    matches_observation,
    missing_activity,
    quiet_mask,
    side_explained,
    weak_bed,
)
from bvr.decomposer.vocal_bus_guides import retained_guides
from bvr.decomposer.vocal_bus_stereo import channel_estimate


def test_a_short_cue_cannot_hide_in_a_quiet_whole_program_bed():
    rate = 1000
    x = np.ones(60000, dtype="float32")
    bed = 0.02 * x
    x[:320] = 0.035
    bed[:320] = 0.025
    assert weak_bed(x, bed, rate)
    bed[20000:20320] = 0.80
    assert np.linalg.norm(bed) < 0.1 * np.linalg.norm(x)
    assert not weak_bed(x, bed, rate)
    assert not weak_bed(x * 0, bed * 0, rate)


def test_an_extra_slot_requires_more_than_a_boundary_frame_of_missing_overlap():
    rate = 1000
    a = np.ones(4000)
    b = 2 * a
    track = lambda x: SimpleNamespace(audio=x)
    full = list(map(track, (a, b)))
    lost = b.copy()
    lost[:160] = 0
    assert not missing_activity([track(a), track(lost)], full, rate)
    lost[:600] = 0
    assert missing_activity([track(a), track(lost)], full, rate)
    assert not missing_activity(full, list(reversed(full)), rate)


def test_cross_observation_cannot_swap_words_within_a_single_global_assignment():
    rng = np.random.default_rng(163)
    s = rng.normal(0, 0.03, (3, 64000)).astype("float32")
    x = s.sum(0)
    views = [s[[1, 0, 2]], s[[2, 1, 0]], s]
    rate = 16000
    tracks = lambda sources: [SimpleNamespace(audio=z) for z in sources]
    assert matches_observation(x, tracks(s), views, rate)
    mixup = s.copy()
    sl = slice(3 * 5120, 4 * 5120)
    mixup[[0, 1], sl] = s[[1, 0], sl]
    assert not matches_observation(x, tracks(mixup), views, rate)


def test_changing_a_role_cannot_hide_a_short_word_in_a_long_quiet_mask():
    rate = 1000
    rendered = np.ones(4000)
    rendered[2000:2040] = 0
    source = rendered.copy()
    source[2000:2040] = 0.02
    assert quiet_mask(source, rendered, rate)
    source[2000:2040] = 0.35
    assert np.linalg.norm(source - rendered) < 0.05 * np.linalg.norm(source)
    assert not quiet_mask(source, rendered, rate)


def test_stereo_keeps_the_mid_sum_and_cannot_explain_an_unrelated_side_source():
    rng = np.random.default_rng(71)
    s = rng.normal(0, 0.04, (3, 12000)).astype("float32")
    pan = np.array([0.55, -0.35, 0.06])[:, None]
    side = (s * pan).sum(0)
    g = np.stack([1 + pan, 1 - pan])[:, :, 0]
    obs = g[:, :, None] * s[None, :, :]
    x = s.sum(0)
    found = channel_estimate(x, side, obs, g, 16000)
    assert np.linalg.norm(x - found.sum(0)) < 1e-5 * np.linalg.norm(x)
    assert np.linalg.norm(s - found) < 1e-5 * np.linalg.norm(s)
    tracks = [SimpleNamespace(audio=z) for z in found]
    assert side_explained(side, tracks, x, 16000)
    side[:4000] += rng.normal(0, 0.06, 4000)
    assert not side_explained(side, tracks, x, 16000)


def test_a_matching_known_guide_is_retained_but_a_mixed_or_unknown_guide_is_not():
    from dataclasses import replace

    rng = np.random.default_rng(109)
    a, b = rng.normal(0, 0.04, (2, 8000)).astype("float32")

    def candidate(x, label):
        return _SpeechCandidate(
            x, ((0.0, 0.5, 0.95),), np.ones(4), 0.95, ("new",), speaker_id=label
        )

    ca, cb = candidate(a, "A"), candidate(b, None)
    prior = replace(ca, audio=0.99 * a, origins=("old",))
    saved, kept = retained_guides([prior], [cb, ca], 16000)
    assert kept and saved[1].audio is prior.audio
    for bad in (
        replace(prior, speaker_id=None),
        replace(prior, identity_ambiguous=True),
        replace(prior, audio=0.8 * a + 0.8 * b),
    ):
        assert not retained_guides([bad], [cb, ca], 16000)[1]


def test_only_independently_supported_quiet_edges_are_restored():
    from bvr.decomposer.vocal_bus_edges import supported_edges

    rate = 16000
    rng = np.random.default_rng(95)
    z = rng.normal(0, 0.003, 2 * rate).astype("float32")
    z[rate:] = rng.normal(0, 0.025, rate)
    ear = np.stack([1.6 * z, 0.4 * z])
    side = 0.6 * z
    # The quieter ear is inconclusive; the measured side still confirms the
    # leading voice. Later both disagree with it, which must leave a gap.
    ear[1, :rate] = -ear[1, :rate]
    side[rate // 2 : 3 * rate // 4] *= -1
    c = _SpeechCandidate(np.zeros_like(z), ((0.90, 2.0, 0.9),), np.ones(4), 0.9, ())
    result = supported_edges(c, z, ear, [1.6, 0.4], side, 0.6, rate, 10)
    assert np.linalg.norm(result.audio[int(0.80 * rate) : int(0.86 * rate)]) > 0
    assert not np.any(result.audio[int(0.55 * rate) : int(0.70 * rate)])
    assert not np.any(result.audio[: int(0.4 * rate)])
    assert np.array_equal(
        result.audio[rate : int(1.7 * rate)], z[rate : int(1.7 * rate)]
    )
