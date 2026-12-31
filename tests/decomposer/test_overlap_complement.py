"""检查补回漏轨时的信号守恒、身份和时序约束。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer import overlap_complement
from bvr.decomposer.mono_consensus import recover_mono
from bvr.decomposer.overlap_complement import recover_complement
from bvr.decomposer.types import _SpeechCandidate


def _candidate(x, index):
    return _SpeechCandidate(
        x,
        ((0, len(x) / 16000, 0.97),),
        np.eye(3)[index],
        0.97,
        ("sepformer:sepformer_3mix",),
    )


@pytest.fixture
def engine(monkeypatch):
    d = object.__new__(Decomposer)
    d._engine_config = EngineConfig()
    d.config = DecompositionConfig(fade_ms=0)
    d._gallery = None
    monkeypatch.setattr(d, "_analyze_candidate", lambda x, origin: _candidate(x, 2))
    monkeypatch.setattr(overlap_complement, "consistent_role", lambda *a: True)
    return d


def _signals():
    return np.random.default_rng(575).normal(0, 0.05, (3, 48000)).astype("float32")


def _views(a, b, c):
    return [np.stack(stems) for stems in [(a, b, c), (c, a, b), (b, c, a)]]


def test_recovers_one_concurrent_voice_without_allocating_the_background(engine):
    a, b, c = _signals()
    noise = np.random.default_rng(107).normal(0, 0.01, len(c)).astype("float32")
    guides = [_candidate(a, 0), _candidate(b, 1)]
    recovered = recover_complement(engine, a + b + c + noise, guides, _views(a, b, c))
    assert recovered is not None
    tracks, bg = recovered
    assert len(tracks) == 3
    assert tracks[0] is guides[0] and tracks[1] is guides[1]
    assert "sepformer:overlap_complement" in tracks[2].origins
    np.testing.assert_allclose(tracks[2].audio, c, atol=1e-7)
    np.testing.assert_allclose(bg, noise, atol=1e-7)


def test_quiet_interjection_needs_independent_overlap_evidence(engine, monkeypatch):
    a, _, c = _signals()
    c *= 0.25
    guides = [_candidate(a, 0)]
    calls = []

    def separate(_, mix):
        calls.append(len(mix))
        return _views(a, np.zeros_like(c), c)

    labels = np.zeros((1, 300, 3))
    labels[0, :, 0] = 1
    engine._music_first_state = None
    engine._blind_separator = object()
    engine._semantic = object()
    engine._diarizer = SimpleNamespace(
        local_activity=lambda signals, offset: (labels, None, 0.01)
    )
    monkeypatch.setattr(overlap_complement, "separation_views", separate)
    assert recover_mono(engine, a + c, guides, c) is None
    assert not calls
    labels[0, 60:240, 1] = 1
    result = recover_mono(engine, a + c, guides, c)
    assert result is not None and len(result[0]) == 2
    assert calls == [len(a)]
    np.testing.assert_allclose(result[0][1].audio, c, atol=1e-7)
    engine.config = replace(engine.config, num_speakers=1)
    assert recover_mono(engine, a + c, guides, c) is None
    assert calls == [len(a)]


@pytest.mark.parametrize(
    "condition",
    ["echo", "same_voice", "no_overlap", "uncertain", "named", "limit", "music"],
)
def test_rejects_repeated_or_unverified_residual(engine, monkeypatch, condition):
    a, b, c = _signals()
    if condition == "echo":
        c = np.roll(a, 1800)
    if condition == "no_overlap":
        a[24000:] = 0
        b[24000:] = 0
        c[:24000] = 0
    guides = [_candidate(a, 0), _candidate(b, 1)]
    if condition == "same_voice":
        guides[0].embedding = np.eye(3)[2]
    if condition == "named":
        guides[1].speaker_id = "known"
    if condition == "limit":
        engine.config = replace(engine.config, max_speakers=2)
    if condition == "music":
        monkeypatch.setattr(overlap_complement, "consistent_role", lambda *a: False)
    views = _views(a, b, c)
    if condition == "uncertain":
        views[-1][1] = c + 0.8 * a
    assert recover_complement(engine, a + b + c, guides, views) is None
