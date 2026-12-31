"""检查补回漏轨时的信号守恒、身份和时序约束。"""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer import overlap_complement
from bvr.decomposer.mono_consensus import recover_mono
from bvr.decomposer.overlap_complement import recover_complement
from bvr.decomposer.types import _SpeechCandidate
from bvr.models.manifest import CONVTASNET_LIBRI3MIX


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


@pytest.fixture
def weak_scene(engine, tmp_path):
    a, noise, weak = _signals()
    noise *= 0.42
    weak *= 0.25
    model = tmp_path / "wide.model"
    model.write_bytes(b"wide")
    witness = SimpleNamespace(
        available=True,
        root=tmp_path,
        asset=replace(
            CONVTASNET_LIBRI3MIX,
            filename=model.name,
            size=4,
            sha256=hashlib.sha256(b"wide").hexdigest(),
        ),
        separate=lambda mix: np.stack([a, noise, weak]),
    )
    engine._wideband = witness
    labels = np.ones((2, 300, 2))
    activity = labels, np.arange(300) * 160, 0.01
    engine._diarizer = SimpleNamespace(local_activity=lambda clips, offset: activity)
    return a, noise, weak, model, activity


def test_verified_weak_voice_preserves_primary_and_unrelated_sound(engine, weak_scene):
    a, noise, weak, _, _ = weak_scene
    primary = _candidate(a.copy(), 0)
    views = _views(a + noise, np.zeros_like(a), weak)
    mix = a + noise + weak
    result = recover_complement(engine, mix, [primary], views)
    assert result is not None
    (kept, added), remaining = result
    assert kept is primary
    np.testing.assert_array_equal(kept.audio, a)
    assert overlap_complement.WEAK_ORIGIN in added.origins
    np.testing.assert_allclose(added.audio, weak, atol=1e-7)
    np.testing.assert_allclose(remaining, noise, atol=1e-7)
    np.testing.assert_allclose(kept.audio + added.audio + remaining, mix, atol=1e-7)


@pytest.mark.parametrize(
    "reason",
    [
        "missing",
        "corrupt",
        "unavailable",
        "same speaker",
        "echo",
        "unrelated overlap",
        "offset",
        "single in remix",
        "shift disagreement",
        "competing",
        "wide disagreement",
        "local disagreement",
        "cancellation",
        "fixed count",
        "pending music",
        "gallery",
        "no speech",
    ],
)
def test_ambiguous_weak_voice_is_not_exported(engine, weak_scene, reason, monkeypatch):
    a, noise, weak, model, activity = weak_scene
    primary = _candidate(a, 0)
    witness = engine._wideband
    if reason in ("missing", "corrupt"):
        if reason == "missing":
            model.unlink()
        else:
            model.write_bytes(b"fake")
        witness.separate = lambda mix: pytest.fail(
            "attempted to load an unverified model"
        )
    if reason == "unavailable":
        witness.separate = lambda mix: None
    if reason == "same speaker":
        primary.embedding = np.eye(3)[2]
    if reason == "echo":
        weak[:] = np.roll(a, 12000) * 0.25
    if reason == "offset":
        engine._diarizer.local_activity = lambda clips, offset: (
            None if offset else activity
        )
    if reason == "single in remix":
        activity[0][1, :, 1] = 0
    if reason == "unrelated overlap":
        weak[:16000] = 0
        activity[0][:, 90:, 1] = 0
    if reason == "wide disagreement":
        witness.separate = lambda mix: np.stack([a, noise, -weak])
    if reason == "local disagreement":
        copy = weak.copy()
        copy[:5120] = 0
        witness.separate = lambda mix: np.stack([a, noise, copy])
    if reason == "fixed count":
        engine.config = replace(engine.config, num_speakers=1)
    if reason == "pending music":
        engine._pending_speech_bus = a
    if reason == "gallery":
        engine._gallery_warning = "missing"
    if reason == "no speech":
        monkeypatch.setattr(overlap_complement, "consistent_role", lambda *args: False)
    rival = noise * 0.6 if reason == "competing" else np.zeros_like(a)
    views = _views(a + noise - rival, rival, weak)
    if reason == "shift disagreement":
        views[-1][1] = -weak
    mix = a + noise + (1.5 if reason == "cancellation" else 1.0) * weak
    assert recover_complement(engine, mix, [primary], views) is None


@pytest.mark.parametrize(
    "reason",
    [
        "disjoint",
        "moving delay",
        "low confidence",
        "empty",
        "nonfinite",
        "small same voice",
    ],
)
def test_weak_voice_needs_concurrent_evidence_and_distinct_identity(
    engine, weak_scene, reason
):
    a, noise, weak, _, activity = weak_scene
    primary = _candidate(a, 0)
    if reason == "disjoint":

        def read(clips, offset):
            labels = activity[0].copy()
            if offset:
                labels[:, :150, 1] = 0
            else:
                labels[:, 150:, 1] = 0
            return labels, activity[1], activity[2]

        engine._diarizer.local_activity = read
    if reason == "moving delay":
        for k, delay in enumerate((947, 1720, 1430, 2557, 1551, 517, 1220, 2647)):
            span = slice(k * 6000, (k + 1) * 6000)
            weak[span] = 0.25 * np.roll(a, delay)[span]
        assert engine._lagged_waveform_correlation(weak, a, 16000) < 0.18
    if reason == "low confidence":
        primary.confidence = 0.36
    if reason == "empty":
        primary.embedding[:] = 0
    if reason == "nonfinite":
        primary.embedding[0] = np.nan
    if reason == "small same voice":
        primary.embedding = 0.25 * np.eye(3)[2]
    views = _views(a + noise, np.zeros_like(a), weak)
    assert recover_complement(engine, a + noise + weak, [primary], views) is None


def test_weak_voice_allows_different_frame_grids(engine, weak_scene):
    a, noise, weak, _, (labels, centers, hop) = weak_scene
    engine._diarizer.local_activity = lambda clips, offset: (
        labels,
        centers + (67 if offset else 0),
        hop,
    )
    views = _views(a + noise, np.zeros_like(a), weak)
    assert (
        recover_complement(engine, a + noise + weak, [_candidate(a, 0)], views)
        is not None
    )
