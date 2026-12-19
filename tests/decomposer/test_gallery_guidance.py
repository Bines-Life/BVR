from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.cli.parser import build_parser
from bvr.config import EngineConfig
from bvr.decomposer.gallery_guidance import (
    _attribute_residual,
    _covers_existing,
    _local_owner,
)
from bvr.decomposer.types import _SpeechCandidate
from bvr.gallery import Gallery

from .helpers import _ThreeBandEmbedder, _tone


def _candidate(audio, origin, embedder):
    return _SpeechCandidate(
        audio, ((0, len(audio) / 16000, 1.0),), embedder.embed(audio), 1.0, (origin,)
    )


def _engine(tmp_path, *, all_enrolled=True):
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(gallery_guided=True)
    engine._engine_config = engine._identity_config = EngineConfig()
    embedder = _ThreeBandEmbedder()
    engine._embedder = engine._identity_embedder = embedder
    gallery = Gallery(
        tmp_path / "demo.sqlite", model_id="tones", model_sha256="test", embedding_dim=3
    )
    for owner, vector in zip(
        ("a", "b", "c") if all_enrolled else ("a", "b"), np.eye(3)
    ):
        gallery.upsert_profile(owner, vector)
    engine._gallery = gallery
    engine._extract_music_first_speech_tracks = lambda _: None
    engine._analyze_candidate = lambda audio, origin: _candidate(
        audio, origin, embedder
    )
    engine._embed_track = lambda audio, intervals: embedder.embed(audio)
    # Each window has the same three frequency sources at arbitrary separator
    # gain and polarity. Alternate the channel permutation between windows.
    calls = []

    def separate(chunk):
        spectrum = np.fft.rfft(chunk)
        freq = np.fft.rfftfreq(len(chunk), 1 / 16000)
        bands = [freq < 330, (freq >= 330) & (freq < 550), freq >= 550]
        stems = [
            np.fft.irfft(spectrum * band, n=len(chunk)).astype("float32") * gain
            for band, gain in zip(bands, (-2.0, 4.0, 0.5))
        ]
        calls.append(len(chunk))
        return stems[::-1] if len(calls) % 2 else stems

    engine._blind_separator = SimpleNamespace(separate=separate, num_sources=3)
    return engine


def test_gallery_guidance_is_opt_in_and_requires_gallery():
    args = build_parser().parse_args(
        ["decompose", "mix.wav", "--out", "out", "--gallery", "voices.sqlite"]
    )
    assert not args.gallery_guided and not DecompositionConfig().gallery_guided
    with pytest.raises(ValueError, match="--gallery"):
        Decomposer(DecompositionConfig(gallery_guided=True))


@pytest.mark.parametrize("all_enrolled", [True, False])
def test_gallery_routing_reassembles_permuted_stems_and_protects_unregistered_voice(
    tmp_path, all_enrolled
):
    engine = _engine(tmp_path, all_enrolled=all_enrolled)
    refs = [_tone(f, 0.12, 6.25) for f in (220, 440, 660)]
    mixture = sum(refs)
    old = [_candidate(refs[2], "test", engine._embedder)]
    old_residual = mixture - old[0].audio
    engine._extract_conventional_speech_tracks = lambda _: (
        old,
        old_residual,
        ["ambiguous_speaker_identities:1"],
    )
    tracks, residual, warnings = engine._extract_speech_tracks(mixture)
    expected = {"a", "b", "c" if all_enrolled else None}
    assert {c.speaker_id for c in tracks} == expected
    for c in tracks:
        ref = refs["abc".index(c.speaker_id or "c")]
        assert np.corrcoef(c.audio, ref)[0, 1] > 0.995
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, mixture, atol=1e-7
    )
    assert warnings == []
    if not all_enrolled:
        # Without consistent speech evidence the unregistered source must
        # stay in its original track, even though the two names match.
        engine._stem_identity_views = lambda _: None
        tracks, residual, warnings = engine._extract_speech_tracks(mixture)
        assert tracks is old and residual is old_residual
        assert warnings == ["ambiguous_speaker_identities:1"]
        assert not _covers_existing(
            old, [_candidate(v, "test", engine._embedder) for v in refs[:2]], 16000
        )


def test_disagreeing_local_identities_and_residual_halves_are_withheld(tmp_path):
    engine = _engine(tmp_path)
    gallery = engine._gallery.search_snapshot()
    switch = np.r_[_tone(220, 0.1, 1.5), _tone(440, 0.1, 1.5)]
    assert _local_owner(engine, gallery, switch) is None
    assert (
        _attribute_residual(
            engine, gallery, _candidate(switch, "test", engine._embedder), {}
        )
        is None
    )
    clean = _candidate(_tone(220, 0.1, 3.0), "test", engine._embedder)
    assert _attribute_residual(engine, gallery, clean, {}) is clean
    assert clean.speaker_id == "a"


def test_near_tied_registered_voices_cannot_claim_a_mask_or_become_an_outsider(
    tmp_path,
):
    engine = _engine(tmp_path)
    engine._gallery.upsert_profile("similar", np.array([0.99, 0.14, 0.0]))
    profiles = engine._gallery.search_snapshot()
    audio = _tone(220, 0.1, 3.0)
    other = _candidate(_tone(660, 0.1, 3.0), "test", engine._embedder)
    assert _local_owner(engine, profiles, audio) is None
    assert (
        _attribute_residual(
            engine, profiles, _candidate(audio, "test", engine._embedder), {"c": other}
        )
        is None
    )


def test_short_residual_only_rejoins_an_independently_confirmed_track(tmp_path):
    engine = _engine(tmp_path)
    profiles = engine._gallery.search_snapshot()
    short = _candidate(_tone(220, 0.1, 1.1), "test", engine._embedder)
    anchor = _candidate(_tone(220, 0.1, 3.0), "test", engine._embedder)
    rival = _candidate(_tone(440, 0.1, 3.0), "test", engine._embedder)
    assert _attribute_residual(engine, profiles, short, {"b": rival}) is None
    assert _attribute_residual(engine, profiles, short, {"a": rival}) is None
    assert (
        _attribute_residual(engine, profiles, short, {"a": anchor, "b": rival}) is short
    )
    assert short.speaker_id == "a"
