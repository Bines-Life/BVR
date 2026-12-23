"""A three-way proposal needs local evidence independent of its excellent global fit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.decomposer.phrase_assignment import phrase_blocks, phrase_order
from bvr.decomposer.prototypes import PrototypeMixin
from bvr.decomposer.residual_witness import anchor_strength, corroborated
from bvr.decomposer.types import _SpeechCandidate


def observations():
    rate = 1000
    sources = np.random.default_rng(402).normal(size=(3, 32 * 320)).astype("float32")
    return (
        rate,
        sources,
        [sources[[2, 0, 1]].copy(), sources[[1, 2, 0]].copy(), sources.copy()],
    )


def test_each_phrase_needs_two_independent_full_mixture_witnesses():
    rate, s, views = observations()
    # A short phrase switches slots in one shifted inference. The two intact
    # runs and the independently separated sources still agree on its owner.
    where = slice(7 * 320, 8 * 320)
    views[2][[0, 1], where] = s[[1, 0], where]
    assert corroborated(s.sum(0), s, views, rate)
    views[0][[1, 2], where] = s[[1, 0], where]
    assert not corroborated(s.sum(0), s, views, rate)


def test_consensus_cannot_omit_a_short_word_even_if_all_models_agree():
    rate, s, views = observations()
    x = s.sum(0)
    x[3 * 320 : 4 * 320] += 2.0 * s[2, 3 * 320 : 4 * 320]
    assert not corroborated(x, s, views, rate)
    assert not corroborated(s.sum(0), s, views[:2], rate)


def test_source_order_never_determines_which_guide_to_subtract():
    _, s, views = observations()
    assert anchor_strength(s[1], views) > 0.99
    assert anchor_strength(s[1] + 0.5 * s[0], views) == 0
    assert anchor_strength(-s[1], views) == 0
    assert anchor_strength(s[1] * 2, views) == 0


def test_pause_plan_covers_the_recording_without_cutting_a_word():
    speech = np.ones(13000, dtype="float32")
    speech[3000:3600] = 0
    speech[7100:7350] = 0
    assert phrase_blocks(speech, 1000) == [(0, 7100), (7100, 13000)]
    speech[7100:7350] = 1
    assert not phrase_blocks(speech, 1000)  # A remaining ten-second phrase is too long.
    speech[7500:7700] = 0
    assert not phrase_blocks(speech, 1000)  # Short dip, not a sufficient common pause.


def test_phrase_mapping_allows_permutations_but_not_a_new_or_ambiguous_talker():
    engine = PrototypeMixin()
    engine.config = DecompositionConfig()
    engine._engine_config = EngineConfig()
    vec = np.eye(4)

    def person(v):
        return _SpeechCandidate(np.zeros(20), ((0, 1, 1),), v, 1, ())

    a, b, c, d = map(person, vec)
    ref = [a, b, c]
    assert phrase_order(engine, [c, a], ref) == [2, 0]
    assert phrase_order(engine, [a, d], ref) is None
    assert (
        phrase_order(engine, [a, replace(a, embedding=0.7 * (vec[1] + vec[2]))], ref)
        is None
    )
    assert phrase_order(engine, [replace(b, speaker_id="other")], ref) is None
    assert phrase_order(engine, [b, b], ref) is None


def test_an_existing_triple_is_tried_first_and_an_unusable_new_triple_cannot_hide_a_pair(
    monkeypatch,
):
    from bvr.decomposer import direct_sources as d

    best = ["A", "B", "C"]
    alternative = ["D", "E", "F"]
    pair = ["A", "B"]
    views = [np.zeros(10)] * 3
    pre = SimpleNamespace(parts=best, checks=0)
    monkeypatch.setattr(d, "direct_sources", lambda *a, **kw: (pre.parts, views))

    def review(*args):
        pre.checks += 1
        return alternative

    monkeypatch.setattr(d, "residual_triple", review)
    proposals = d.source_proposals(None, None, [], 2)
    assert next(proposals)[0] is best and pre.checks == 0
    assert next(proposals)[0] is alternative
    pre.parts = pair
    assert [p for p, _ in d.source_proposals(None, None, [], 2)] == [alternative, pair]


def test_consensus_rejects_one_shift_leaking_the_wrong_source_and_conserves_mix():
    from bvr.decomposer.phrase_fusion import consensus_spectrum

    rng = np.random.default_rng(31)
    true = rng.normal(0, 0.05, (3, 12000)).astype("float32")
    x = true.sum(0)
    bad = true.copy()
    bad[1, 2200:7700] += 0.70 * true[2, 2200:7700]
    bad[2, 2200:7700] *= 0.30
    found = consensus_spectrum(x, [true, bad, true, true])
    assert np.linalg.norm(found - true) < 1e-5 * np.linalg.norm(true)
    # Even when the residual and all views missed energy, the three corrected
    # waves must sum to the actual input (not the median of wrong mixtures).
    found = consensus_spectrum(x, [0.85 * true, 0.94 * bad, 0.88 * true, 0.91 * true])
    assert np.linalg.norm(x - found.sum(0)) < 1e-5 * np.linalg.norm(x)
