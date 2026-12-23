from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig
from bvr.cli.parser import build_parser
from bvr.config import EngineConfig
from bvr.decomposer.gallery_anchor import (
    _survives_another_removal,
    recover_anchored_group,
)
from bvr.decomposer.gallery_complement import (
    _verify_mask_complement,
    recover_gallery_complement,
)
from bvr.decomposer.gallery_guidance import (
    _attribute_residual,
    _covers_existing,
    _local_owner,
    corroborate_local_names,
)
from bvr.decomposer.gallery_native import recover_native_identities
from bvr.decomposer.gallery_pair import recover_short_gallery_tracks
from bvr.decomposer.gallery_pair_identity import match_complement_tracks
from bvr.decomposer.gallery_peers import confirm_remaining_identity
from bvr.decomposer.gallery_rate import PeelState, recover_rate_crowd, recover_rate_pair
from bvr.decomposer.types import _SpeechCandidate
from bvr.gallery import Gallery

from .helpers import _ThreeBandEmbedder, _tone


def _candidate(audio, origin, embedder):
    return _SpeechCandidate(
        audio, ((0, len(audio) / 16000, 1.0),), embedder.embed(audio), 1.0, (origin,)
    )


def _engine(tmp_path, *, all_enrolled=True):
    engine = object.__new__(Decomposer)
    engine._extractor = None
    engine.config = DecompositionConfig(gallery_guided=True)
    engine._engine_config = engine._identity_config = EngineConfig()
    engine._segmenter = SimpleNamespace(
        segments=lambda audio, _: [
            SimpleNamespace(start_sample=0, end_sample=len(audio))
        ]
    )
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


def test_remaining_name_requires_two_distinct_voices_after_each_subtraction(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    engine._gallery.upsert_profile("a", np.eye(3)[0], threshold=0.95, replace=True)
    snapshot = engine._gallery.search_snapshot()
    samples = tuple((row["id"], vec) for row, vec in snapshot.profiles)
    gallery = replace(snapshot, enrollments=samples + samples)
    tracks = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440, 660)
    ]
    a, b, c = tracks
    b.speaker_id, c.speaker_id = "b", "c"
    mixture = a.audio + b.audio + c.audio
    engine._track_identity_embedding = lambda tr: (
        np.array([0.8, 0.6, 0]) if tr is a else tr.embedding
    )
    corrupt_last = False
    calls = []

    def separate(_, mix, band, *, alternate):
        present = [tr for tr in tracks if mix @ tr.audio > (tr.audio @ tr.audio) / 2]
        calls.append([tr.speaker_id for tr in present])
        if corrupt_last and len(present) == 2 and present[-1] is c:
            return [a, a]  # The remaining known voice has no independent channel.
        return [replace(tr) for tr in present[::-1]]

    monkeypatch.setattr("bvr.decomposer.gallery_peers.rate_masks", separate)
    confirmed = confirm_remaining_identity(engine, gallery, mixture, tracks)
    assert confirmed is not None and [tr.speaker_id for tr in confirmed] == [
        "a",
        "b",
        "c",
    ]
    assert calls == [[None, "b", "c"], [None, "b"], [None, "c"]]
    assert confirmed[0].audio is a.audio and confirmed[1] is b and confirmed[2] is c
    assert confirmed[0].identity_score >= 0.95 and a.speaker_id is None
    corrupt_last = True
    assert confirm_remaining_identity(engine, gallery, mixture, tracks) is None
    assert confirm_remaining_identity(engine, snapshot, mixture, tracks) is None
    assert (
        confirm_remaining_identity(engine, gallery, a.audio + b.audio, [a, b]) is None
    )


@pytest.mark.parametrize(
    "condition,accepted",
    [
        ("one_weak_target", True),
        ("only_original_strong", False),
        ("weak_peer", False),
        ("extra_target_pair_channel", False),
        ("extra_strong_pair_channel", False),
        ("wrong_target", False),
        ("personal_cutoff", False),
    ],
)
def test_peer_consensus_requires_identity_after_omitting_each_mixture(
    tmp_path, monkeypatch, condition, accepted
):
    engine = _engine(tmp_path)
    if condition == "personal_cutoff":
        engine._gallery.set_threshold("a", 0.9)
    snapshot = engine._gallery.search_snapshot()
    samples = tuple((row["id"], vec) for row, vec in snapshot.profiles)
    gallery = replace(snapshot, enrollments=samples + samples)
    tracks = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440, 660)
    ]
    a, b, c = tracks
    b.speaker_id, c.speaker_id = "b", "c"
    engine._track_identity_embedding = lambda tr: tr.embedding
    weak = np.array([0.72, 0.695, 0.0])

    def separate(_, mix, band, *, alternate):
        present = [tr for tr in tracks if mix @ tr.audio > (tr.audio @ tr.audio) / 2]
        result = []
        for tr in present:
            vector = tr.embedding
            if (
                tr is a
                and len(present) == 2
                and (present[-1] is c or condition == "only_original_strong")
            ):
                vector = weak[::-1] if condition == "wrong_target" else weak
            if tr is c and len(present) == 2 and condition == "weak_peer":
                vector = weak[::-1]
            result.append(replace(tr, embedding=vector))
        if len(present) == 2 and (
            (condition == "extra_target_pair_channel" and present[-1] is c)
            or (condition == "extra_strong_pair_channel" and present[-1] is b)
        ):
            result.append(c if present[-1] is b else b)
        return result

    monkeypatch.setattr("bvr.decomposer.gallery_peers.rate_masks", separate)
    result = confirm_remaining_identity(
        engine, gallery, a.audio + b.audio + c.audio, tracks
    )
    if accepted:
        assert [tr.speaker_id for tr in result] == ["a", "b", "c"]
        assert result[0].origins[-1] == "gallery:peer_consensus"
        assert result[0].audio is a.audio
    else:
        assert result is None


def test_native_fragment_join_requires_shared_waveform_and_enrollment(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    samples = tuple((row["id"], vector) for row, vector in snapshot.profiles)
    enrolled = replace(snapshot, enrollments=samples + samples)
    part = _tone(220, 0.1, 1.2)
    silence = np.zeros_like(part)
    origin = "sepformer:sepformer_3mix"
    left = _candidate(np.concatenate((part, part, silence)), origin, engine._embedder)
    right = _candidate(np.concatenate((part, silence, part)), origin, engine._embedder)
    peer = replace(
        _candidate(_tone(660, 0.1, 3.6), origin, engine._embedder), speaker_id="c"
    )

    def vector(tr):
        # The two fragments share a gallery owner but retain enough timbre
        # detail to align them separately under a channel permutation.
        if tr.embedding[2] == 1:
            return tr.embedding
        _, middle, end = np.split(tr.audio, 3)
        balance = np.linalg.norm(middle) - np.linalg.norm(end)
        return np.array([1.0, 0.5 * np.sign(balance), 0.0])

    engine._track_identity_embedding = vector

    def recover(pieces, profiles):
        monkeypatch.setattr(
            "bvr.decomposer.gallery_native.rate_masks", lambda *a, **kw: pieces[::-1]
        )
        return recover_native_identities(
            engine, sum(t.audio for t in pieces), pieces, profiles
        )

    tracks = [left, right, peer]
    merged = recover(tracks, enrolled)
    assert merged is not None and [tr.speaker_id for tr in merged] == ["a", "c"]
    np.testing.assert_allclose(merged[0].audio, left.audio + right.audio, atol=1e-6)
    assert left.speaker_id is right.speaker_id is None
    assert recover(tracks, snapshot) is None
    different = replace(right, audio=np.concatenate((-part, silence, part)))
    assert recover([left, different, peer], enrolled) is None
    engine.config = replace(engine.config, num_speakers=3)
    assert recover(tracks, enrolled) is None


def test_rival_estimate_confirms_one_registered_voice_and_retains_the_outsider(
    tmp_path,
):
    engine = _engine(tmp_path, all_enrolled=False)
    first, second = [_tone(f, 0.1, 3.0) for f in (220, 660)]
    speech = first + second
    profiles = engine._gallery.search_snapshot()
    engine._extractor = SimpleNamespace(extract=lambda _, ref: -2 * ref)
    result = recover_short_gallery_tracks(engine, speech, [], profiles)
    assert result is not None
    tracks, residual = result
    assert {c.speaker_id for c in tracks} == {"a", None}
    for track in tracks:
        ref = first if track.speaker_id else second
        assert np.corrcoef(track.audio, ref)[0, 1] > 0.99
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, speech, atol=1e-7
    )
    engine._extractor = SimpleNamespace(extract=lambda mix, ref: mix - ref)
    alternate = recover_short_gallery_tracks(engine, speech, [], profiles)
    assert alternate is not None
    assert all(c.origins == ("sepformer:gallery_rate_pair",) for c in alternate[0])
    assert {c.speaker_id for c in alternate[0]} == {"a", None}
    separate = engine._blind_separator.separate
    engine._blind_separator.separate = lambda chunk: (
        separate(chunk)
        if len(chunk) == len(speech)
        else (chunk, np.zeros_like(chunk), np.zeros_like(chunk))
    )
    assert recover_short_gallery_tracks(engine, speech, [], profiles) is None


def test_native_name_follows_the_same_waveform_at_both_rates(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    origin = "sepformer:sepformer_3mix"
    first = _candidate(
        _tone(220, 0.1, 2) + _tone(3100, 0.04, 2), origin, engine._embedder
    )
    second = replace(
        _candidate(_tone(440, 0.1, 2), origin, engine._embedder), speaker_id="b"
    )
    high = _tone(6100, 0.03, 2)
    speech = first.audio + second.audio + high

    def recover(alternate):
        monkeypatch.setattr(
            "bvr.decomposer.gallery_native.rate_masks", lambda *a, **kw: alternate
        )
        return recover_native_identities(engine, speech, [first, second], snapshot)

    identified = recover([second, first])
    assert identified is not None and identified[0].speaker_id == "a"
    assert identified[1] is second and first.speaker_id is None
    assert np.corrcoef(identified[0].audio - first.audio, high)[0, 1] > 0.98
    assert recover([second, second]) is None


def test_two_rate_views_can_retire_only_an_unsupported_name_on_the_same_waveform(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    gallery = Gallery(
        tmp_path / "cohort.sqlite",
        model_id="cohort",
        model_sha256="test",
        embedding_dim=5,
    )
    for i, name in enumerate(("a", "b", "c"), 1):
        v = np.zeros(5)
        v[0], v[i] = 0.8, 0.6
        gallery.upsert_profile(name, v)
    snapshot = gallery.search_snapshot()
    engine._track_identity_embedding = lambda track: track.embedding
    first, second = [
        _candidate(_tone(f, 0.1, 2), "blind", engine._embedder) for f in (220, 440)
    ]
    first.embedding = np.array([0.8, 0.6, 0, 0, 0])
    second.embedding = np.array([0.6, 0, 0, 0.25, 0.76])
    prior = replace(second, embedding=np.array([0.6, 0, 0.25, 0, 0.76]))
    engine._assign_known_identities([prior], snapshot=snapshot)
    assert prior.speaker_id == "b"
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks",
        lambda *args, **kwargs: [second, first],
    )

    def recover(old):
        return recover_rate_pair(
            engine,
            snapshot,
            first.audio + second.audio,
            [first, second],
            [old],
            np.empty(0),
            allow_turn_merges=False,
        )

    result = recover(prior)
    assert result is not None
    tracks, residual = result
    assert {c.speaker_id for c in tracks} == {"a", None}
    outsider = next(c for c in tracks if c.speaker_id is None)
    assert outsider.identity_ambiguous and outsider.identity_score is None
    np.testing.assert_array_equal(outsider.audio, second.audio)
    np.testing.assert_allclose(residual, 0, atol=1e-7)
    assert prior.speaker_id == "b"
    assert recover(replace(prior, embedding=np.array([0.8, 0, 0.6, 0, 0]))) is None
    assert recover(replace(prior, audio=first.audio)) is None


def test_turn_coverage_respects_slice_boundaries_and_detects_a_missing_voice(tmp_path):
    engine = _engine(tmp_path)
    voices = [
        _candidate(_tone(f, 0.1, 2), "test", engine._embedder) for f in (220, 440)
    ]
    short = _candidate(voices[0].audio.copy(), "turn", engine._embedder)
    short.audio[2400:] = 0
    short.clips = ((0, 0.15, 1.0),)
    assert not _covers_existing([short], voices, 16000)
    assert _covers_existing([short], voices, 16000, align_to_clips=True)
    assert not _covers_existing([short], voices[1:], 16000, align_to_clips=True)

    # Crosstalk gating can attenuate several syllables inside a single clip.
    gated = replace(voices[0], audio=voices[0].audio.copy())
    gated.audio.reshape(-1, 1600)[::2] = 0
    assert not _covers_existing([gated], voices, 16000)
    assert _covers_existing([gated], voices, 16000, gain_window_seconds=0.1)
    assert not _covers_existing([gated], voices[1:], 16000, gain_window_seconds=0.1)


@pytest.mark.parametrize("earlier", [False, True])
def test_remove_anonymous_anchor_before_matching_residual_group(
    tmp_path, monkeypatch, earlier
):
    engine = _engine(tmp_path)
    gallery = Gallery(
        tmp_path / "group.sqlite", model_id="unit", model_sha256="test", embedding_dim=5
    )
    for name, prototype in zip("abcd", np.eye(5)):
        gallery.upsert_profile(name, prototype)
    snapshot = gallery.search_snapshot()
    engine._track_identity_embedding = lambda track: track.embedding
    waves = np.stack([_tone(hz, 0.08, 2) for hz in (200, 400, 600, 800, 1000)])

    def track(audio, origin="test"):
        embedding = np.abs(waves @ audio)
        return _SpeechCandidate(
            audio,
            ((0.0, 2.0, 1.0),),
            embedding / np.linalg.norm(embedding),
            1.0,
            (origin,),
        )

    a, b, c, d, anonymous = waves
    left = a + b + c
    original = [track(anonymous), track(a + b), track(c)]
    state = PeelState(
        left + anonymous, original, original[::-1], {"d": d} if earlier else {}
    )
    mixture = state.residual + d if earlier else state.residual
    previous = [track(anonymous), track(b + c)]
    calls = []

    def masks(_engine, residual, band, *, alternate):
        np.testing.assert_allclose(residual, left, atol=1e-7)
        calls.append(alternate)
        return [track(y) for y in ((b, c, a) if alternate else (a, b, c))]

    monkeypatch.setattr("bvr.decomposer.gallery_anchor.rate_masks", masks)
    monkeypatch.setattr(
        "bvr.decomposer.gallery_anchor._analyze_local_track",
        lambda _, y, origin: track(y, origin),
    )
    result = recover_anchored_group(
        engine, snapshot, mixture, [state], previous, np.empty(0), 5
    )
    assert result is not None and calls == [False, True]
    tracks, residual = result
    assert {t.speaker_id for t in tracks} == (
        {None, "a", "b", "c", "d"} if earlier else {None, "a", "b", "c"}
    )
    assert next(t for t in tracks if t.speaker_id is None).identity_ambiguous
    np.testing.assert_allclose(residual, 0, atol=1e-7)
    # A known name on a different pre-existing waveform cannot be displaced.
    assert (
        recover_anchored_group(
            engine,
            snapshot,
            mixture,
            [state],
            [previous[0], replace(track(b), speaker_id="c")],
            np.empty(0),
            5,
        )
        is None
    )
    previous[0].speaker_id = "d"
    assert (
        recover_anchored_group(
            engine, snapshot, mixture, [state], previous[:1], np.empty(0), 5
        )
        is None
    )


def test_new_guest_must_reappear_after_subtracting_a_named_peer(tmp_path, monkeypatch):
    engine = _engine(tmp_path, all_enrolled=False)
    snapshot = engine._gallery.search_snapshot()
    guest = _candidate(_tone(660, 0.1, 2), "test", engine._embedder)
    peer = _candidate(_tone(440, 0.1, 2) + 0.3 * guest.audio, "test", engine._embedder)
    louder = _candidate(_tone(220, 0.3, 2), "test", engine._embedder)
    louder.speaker_id = "a"
    peer.speaker_id = "b"
    rendered_peer = replace(peer, audio=0.8 * peer.audio)
    tracks = [louder, rendered_peer, guest]
    views = [
        (louder, louder, louder),
        (peer, peer, rendered_peer),
        (guest, guest, guest),
    ]
    rest = louder.audio + peer.audio + guest.audio
    observations = []

    def masks(_engine, residual, band, *, alternate):
        np.testing.assert_allclose(residual, louder.audio + guest.audio, atol=1e-7)
        return observations.pop(0)

    monkeypatch.setattr("bvr.decomposer.gallery_anchor.rate_masks", masks)
    observations.extend([[guest], [guest]])
    assert _survives_another_removal(engine, snapshot, tracks, views, rest, np.empty(0))
    observations.extend([[guest], [peer]])
    assert not _survives_another_removal(
        engine, snapshot, tracks, views, rest, np.empty(0)
    )


def test_assembled_name_competes_with_individual_enrollments(tmp_path):
    engine = _engine(tmp_path)
    engine._track_identity_embedding = lambda track: track.embedding
    gallery = engine._gallery

    def direction(angle):
        angle = np.deg2rad(angle)
        return np.array([np.cos(angle), np.sin(angle), 0])

    def register(name, prototype, examples):
        gallery.upsert_profile(
            name,
            direction(prototype),
            replace=True,
            enrollments=[
                {"embedding": direction(d), "duration_seconds": 2, "quality_score": 1}
                for d in examples
            ],
        )

    register("a", 0, [0, 0])
    register("b", 180, [180, 180])
    register("c", -15, [-30, 0])
    old = gallery.search_snapshot(include_enrollments=True)
    source = _candidate(
        _tone(220, 0.1, 2), "sepformer:gallery_guided", engine._embedder
    )
    source.embedding = direction(55)
    engine._assign_known_identities([source], snapshot=old)
    assert source.speaker_id == "a"
    track = replace(source)
    # Updating an enrollment after taking the snapshot must not change its vote.
    register("c", -15, [-15, -15])
    assert corroborate_local_names(engine, old, [track]) == 1
    assert track.speaker_id is track.display_name is track.identity_score is None
    assert (
        track.identity_ambiguous
        and track.audio is source.audio
        and track.clips == source.clips
    )
    for snap in [
        gallery.search_snapshot(),
        gallery.search_snapshot(include_enrollments=True),
    ]:
        assert corroborate_local_names(engine, snap, [source]) == 0
    assert (
        corroborate_local_names(engine, old, [replace(source, origins=("blind",))]) == 0
    )
    register("c", -15, [-30, 0])
    gallery.set_threshold("a", 0.55)
    assert (
        corroborate_local_names(
            engine, gallery.search_snapshot(include_enrollments=True), [source]
        )
        == 0
    )


def test_competing_name_can_be_reserved_only_by_an_independently_confirmed_peer(
    tmp_path,
):
    engine = _engine(tmp_path)
    engine._track_identity_embedding = lambda c: c.embedding
    gallery = Gallery(
        tmp_path / "pair.sqlite", model_id="unit", model_sha256="test", embedding_dim=5
    )
    for name, vector in zip("abc", np.eye(5)):
        gallery.upsert_profile(name, vector)
    snapshot = gallery.search_snapshot()

    def track(hz, vector):
        audio = _tone(hz, 0.1, 2.0)
        embedding = np.asarray(vector, dtype=np.float32)
        return _SpeechCandidate(
            audio,
            ((0.0, 2.0, 1.0),),
            embedding / np.linalg.norm(embedding),
            1.0,
            ("test",),
        )

    a = track(220, [0.8, 0, 0, 0.6, 0])
    b = track(440, [0, 0.82, 0, 0, 0.57])
    contaminated = track(440, [0.64, 0.56, 0, 0, 0.52])
    assert snapshot.search(contaminated.embedding, top_k=1)[0]["speaker_id"] == "a"
    previous = [b, replace(a, speaker_id="a")]
    for left, right in (([a, b], [a, contaminated]), ([a, contaminated], [a, b])):
        result = match_complement_tracks(engine, snapshot, previous, left, right)
        assert result is not None and [c.speaker_id for c in result] == ["a", "b"]
        assert result[1].identity_score == pytest.approx(b.embedding[1])
    assert b.speaker_id is None
    impostor = track(440, [0.96, 0.14, 0, 0, 0.25])
    assert (
        match_complement_tracks(engine, snapshot, previous, [a, b], [a, impostor])
        is None
    )
    assert (
        match_complement_tracks(engine, snapshot, [a, a], [a, b], [a, contaminated])
        is None
    )


def test_named_complement_must_be_reproduced_by_extraction_and_protect_a_quiet_third_voice(
    tmp_path,
):
    engine = _engine(tmp_path)
    snapshot = engine._gallery.search_snapshot()
    a, b, c = [
        _candidate(_tone(hz, level, 2.0), "test", engine._embedder)
        for hz, level in ((220, 0.1), (440, 0.1), (660, 0.01))
    ]
    old = replace(a, speaker_id="a")
    mixture = a.audio + b.audio
    leakage = _candidate(0.1 * mixture, "test", engine._embedder)

    def extract(x, reference):
        np.testing.assert_array_equal(reference, b.audio)
        return 0.7 * reference

    engine._extractor = SimpleNamespace(extract=extract)
    candidates = [replace(a), replace(b)]
    result = _verify_mask_complement(
        engine, snapshot, mixture, old, [leakage, b, a], candidates
    )
    assert result is not None
    tracks, residual = result
    assert [t.speaker_id for t in tracks] == ["a", "b"]
    np.testing.assert_allclose(
        tracks[0].audio + tracks[1].audio + residual, mixture, atol=1e-7
    )
    assert (
        _verify_mask_complement(engine, snapshot, mixture, old, [c, b, a], candidates)
        is None
    )
    engine._extractor = SimpleNamespace(extract=lambda *_: a.audio)
    assert (
        _verify_mask_complement(
            engine, snapshot, mixture, old, [leakage, b, a], candidates
        )
        is None
    )


def test_remainder_can_win_a_weak_name_from_an_anchor_without_losing_its_waveform(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    gallery = Gallery(
        tmp_path / "competition.sqlite",
        model_id="test",
        model_sha256="test",
        embedding_dim=5,
    )
    for i, name in enumerate("abc", 1):
        vector = np.zeros(5)
        vector[0], vector[i] = 0.8, 0.6
        gallery.upsert_profile(name, vector)
    profiles = gallery.search_snapshot()
    first, second = [_tone(f, 0.1, 3) for f in (220, 440)]
    mix = first + second
    exact = np.array([0.8, 0, 0.6, 0, 0])
    similar = np.array([0.6, 0, 0.25, 0, 0.76])
    similar /= np.linalg.norm(similar)
    engine._track_identity_embedding = lambda c: (
        exact
        if c.origins == ("strong",) or c.audio @ second > c.audio @ first
        else similar
    )
    candidate = lambda audio: _candidate(audio, "blind", engine._embedder)
    native = [candidate(first), candidate(second * 0.8), candidate(second * 0.2)]
    alternative = [candidate(second), candidate(first)]
    monkeypatch.setattr(
        "bvr.decomposer.gallery_complement.rate_masks", lambda *a, **k: alternative
    )
    old = replace(native[0], speaker_id="b")
    previous = [old, candidate(second * 0.2)]
    result = recover_gallery_complement(
        engine, profiles, mix, native, previous, np.empty(0)
    )
    assert result is not None
    tracks, residual = result
    named = next(c for c in tracks if c.speaker_id == "b")
    unknown = next(c for c in tracks if c.speaker_id is None)
    assert np.corrcoef(named.audio, second)[0, 1] > 0.99
    np.testing.assert_array_equal(unknown.audio, first)
    assert unknown.identity_ambiguous and unknown.identity_score is None
    assert old.speaker_id == "b" and native[0].speaker_id is None
    np.testing.assert_allclose(named.audio + unknown.audio + residual, mix, atol=1e-7)
    previous[0] = replace(old, origins=("strong",))
    assert (
        recover_gallery_complement(engine, profiles, mix, native, previous, np.empty(0))
        is None
    )
    previous[0] = old
    alternative[:] = [candidate(first), candidate(first)]
    assert (
        recover_gallery_complement(engine, profiles, mix, native, previous, np.empty(0))
        is None
    )


def test_rejoin_a_split_registered_voice_only_if_a_second_render_confirms_it(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path, all_enrolled=False)
    engine.config = DecompositionConfig(gallery_guided=True, num_speakers=2)
    other, registered = [_tone(f, 0.1, 3.0) for f in (660, 220)]
    first = registered.copy()
    first[len(first) // 2 :] = 0

    def candidate(audio):
        return _candidate(audio, "native", engine._embedder)

    survivor = candidate(other)
    native = [candidate(first), survivor, candidate(registered - first)]
    alternate = [candidate(registered), survivor]
    monkeypatch.setattr(
        "bvr.decomposer.gallery_pair.rate_masks", lambda *a, **k: native
    )
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks", lambda *a, **k: alternate
    )
    profiles = engine._gallery.search_snapshot()

    def recover(old):
        return recover_short_gallery_tracks(engine, registered + other, [old], profiles)

    result = recover(survivor)
    assert result is not None
    tracks, residual = result
    assert {c.speaker_id for c in tracks} == {"a", None}
    assert all("gallery:rejoined_voice" in c.origins for c in tracks)
    assert (
        np.corrcoef(next(c.audio for c in tracks if c.speaker_id), registered)[0, 1]
        > 0.99
    )
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, registered + other, atol=1e-7
    )
    assert recover(replace(survivor, speaker_id="a")) is None
    # At the second rate the two fragments stay on separate channels.
    alternate[:] = native
    assert recover(survivor) is None


def test_brief_rival_with_two_similar_gallery_matches_can_keep_an_anonymous_track(
    tmp_path,
):
    engine = _engine(tmp_path, all_enrolled=False)
    engine._gallery.upsert_profile("similar1", np.array([0.1, 0.0, 0.99]))
    engine._gallery.upsert_profile("similar2", np.array([0.0, 0.1, 0.99]))
    profiles = engine._gallery.search_snapshot()
    engine._extractor = SimpleNamespace(extract=lambda _, ref: ref)
    first = _tone(220, 0.1, 3.0)
    brief = np.pad(_tone(660, 0.1, 1.1), (16000, 14400))

    def active_candidate(audio, origin):
        c = _candidate(audio, origin, engine._embedder)
        active = np.flatnonzero(np.abs(audio) > np.max(np.abs(audio)) * 0.05)
        c.clips = ((active[0] / 16000, (active[-1] + 1) / 16000, 1.0),)
        return c

    engine._analyze_candidate = active_candidate
    known = _candidate(first, "test", engine._embedder)
    engine._assign_known_identities([known], snapshot=profiles)
    assert known.speaker_id == "a"
    result = recover_short_gallery_tracks(engine, first + brief, [known], profiles)
    assert result is not None
    tracks, _ = result
    (unnamed,) = (c for c in tracks if c.speaker_id is None)
    assert unnamed.identity_ambiguous and unnamed.identity_score is None
    assert np.corrcoef(unnamed.audio, brief)[0, 1] > 0.99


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


@pytest.mark.parametrize("with_outsider", [False, True])
def test_recursive_attribution_finds_four_overlapping_voices_and_protects_prior_tracks(
    tmp_path,
    with_outsider,
):
    engine = _engine(tmp_path)
    rate = engine.sample_rate
    frequencies = np.array([220, 440, 660, 880])
    names = ("a", "b", "c", "d")
    refs = [_tone(f, 0.1, 2.5) for f in frequencies]

    def embed(chunk, sample_rate=16000):
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        scores = spec[np.round(frequencies * len(chunk) / sample_rate).astype(int)]
        return (scores / max(1e-12, np.linalg.norm(scores))).astype(np.float32)

    # Three channels can expose two individual voices plus a composite. The
    # third channel's voices split only after another pass on the residual.
    def separate(chunk):
        spec = np.fft.rfft(chunk)
        bins = np.round(frequencies * len(chunk) / rate).astype(int)
        a, b = bins[np.argsort(np.abs(spec[bins]))[-2:]]
        left, right = np.zeros_like(spec), np.zeros_like(spec)
        left[a], right[b] = spec[a], spec[b]
        return [
            np.fft.irfft(y, n=len(chunk)).astype(np.float32) * gain
            for y, gain in zip((left, right, spec - left - right), (-1, 2, 0.5))
        ]

    model = SimpleNamespace(embed=embed)
    engine._embedder = engine._identity_embedder = model
    engine._gallery = Gallery(
        tmp_path / "four.sqlite", model_id="tones", model_sha256="test", embedding_dim=4
    )
    for name, vector in zip(names, np.eye(4), strict=True):
        if not with_outsider or name != "d":
            engine._gallery.upsert_profile(name, vector)
    engine._blind_separator = SimpleNamespace(separate=separate, num_sources=3)
    engine._embed_track = lambda y, _: embed(y)
    engine._analyze_candidate = lambda y, origin: _candidate(y, origin, model)
    prior = [_candidate(refs[0], "prior", model)]
    if with_outsider:
        # The unregistered source is too loud to leave as an unmodelled
        # residual. Its previous track carries enough speech for two probes.
        prior.append(_candidate(refs[3], "prior", model))
        engine._assign_known_identities(prior)
    engine._extract_conventional_speech_tracks = lambda mix: (
        prior,
        mix - sum(c.audio for c in prior),
        [],
    )
    tracks, residual, warnings = engine._extract_speech_tracks(sum(refs))
    assert warnings == []
    expected = {"a", "b", "c", None if with_outsider else "d"}
    assert {c.speaker_id for c in tracks} == expected
    if with_outsider:
        local = next(c for c in tracks if c.speaker_id is None)
        assert "gallery:local_reference" in local.origins
        assert len(engine._gallery.list_profiles()) == 3
    assert all("sepformer:gallery_recursive" in c.origins for c in tracks)
    for track in tracks:
        assert (
            np.corrcoef(track.audio, refs[names.index(track.speaker_id or "d")])[0, 1]
            > 0.99
        )
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, sum(refs), atol=1e-7
    )
    # A sparse scene must preserve the previous result. With a perfect
    # four-speaker solution the equal-count alternative cannot improve it.
    assert engine._extract_speech_tracks(refs[0] + refs[1])[0] is prior
    prior[:] = [_candidate(ref, "prior", model) for ref in refs]
    assert engine._extract_speech_tracks(sum(refs))[0] is prior


def test_recursive_name_requires_support_from_the_separated_band(tmp_path):
    from bvr.decomposer.gallery_overlap import _verify_claims

    engine = _engine(tmp_path)
    profiles = engine._gallery.search_snapshot()
    tracks = {
        name: _candidate(_tone(f, 0.1, 3), "test", engine._embedder)
        for name, f in zip("abc", (220, 440, 660))
    }
    outsider = tracks["c"]
    # The output high band suggests C, while the actual separator output
    # has no unique winner. Test both paths through the real gallery lookup.
    extract = engine._track_identity_embedding
    engine._track_identity_embedding = lambda track: (
        np.ones(3)
        if track is not outsider and np.argmax(track.embedding) == 2
        else extract(track)
    )
    assert _verify_claims(engine, profiles, tracks)
    assert outsider.speaker_id is None and outsider.identity_ambiguous
    assert [tracks[name].speaker_id for name in "ab"] == ["a", "b"]
    engine._stem_identity_views = lambda _: None
    assert not _verify_claims(engine, profiles, tracks)
    engine._track_identity_embedding = lambda _: None
    assert not _verify_claims(engine, profiles, tracks)


def test_local_voice_requires_matching_waveform_and_a_margin_over_the_gallery(tmp_path):
    from bvr.decomposer.gallery_overlap import _confirm_local_track, _local_reference

    engine = _engine(tmp_path, all_enrolled=False)
    named = {
        name: _candidate(_tone(f, 0.1, 2), "test", engine._embedder)
        for name, f in (("a", 220), ("b", 440))
    }
    old = _candidate(_tone(660, 0.1, 2), "test", engine._embedder)
    engine._assign_known_identities([*named.values(), old])
    anchor = _local_reference(engine, [*named.values(), old])
    assert anchor is not None
    gallery = engine._gallery.search_snapshot()
    # Same embedding, unrelated phase: an enrolled-voice mixup cannot
    # masquerade as support from the earlier waveform.
    different = np.sin(2 * np.pi * 660 * np.arange(len(old.audio)) / 16000).astype(
        np.float32
    )
    track = _candidate(different, "test", engine._embedder)
    assert not _confirm_local_track(engine, gallery, anchor, track, named)
    clean = _candidate(old.audio.copy(), "test", engine._embedder)
    assert _confirm_local_track(engine, gallery, anchor, clean, named)
    engine._gallery.upsert_profile("lookalike", np.array([0.0, 0.1, 0.995]))
    assert not _confirm_local_track(
        engine, engine._gallery.search_snapshot(), anchor, clean, named
    )


def test_rate_recursion_removes_only_voices_confirmed_in_both_renders(
    tmp_path, monkeypatch
):
    engine = _engine(tmp_path)
    refs = np.stack([_tone(f, 0.1, 2.5) for f in (220, 440, 660, 880)])
    gallery = Gallery(
        tmp_path / "recursive.sqlite",
        model_id="four",
        model_sha256="test",
        embedding_dim=4,
    )
    for name, row in zip("abcd", np.eye(4), strict=True):
        gallery.upsert_profile(name, row)
    snap = gallery.search_snapshot()
    engine._track_identity_embedding = lambda c: c.embedding

    def track(audio, origin):
        vector = np.abs(refs @ audio)
        return _SpeechCandidate(
            audio, ((0.0, 2.5, 1.0),), vector / np.linalg.norm(vector), 1.0, (origin,)
        )

    def masks(_engine, residual, _band, *, alternate):
        gains = (refs @ residual) / np.sum(refs**2, axis=1)
        present = [r * gain for r, gain in zip(refs, gains, strict=True) if gain > 0.05]
        if len(present) > 3:
            present = [*present[:2], present[2] + present[3]]
        return [
            track(wave, "test") for wave in (present[::-1] if alternate else present)
        ]

    band = np.empty(0)
    mix = refs.sum(axis=0)
    initial = masks(engine, mix, band, alternate=False)
    monkeypatch.setattr("bvr.decomposer.gallery_rate.rate_masks", masks)
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate._analyze_local_track",
        lambda _, y, origin: track(y, origin),
    )
    result = recover_rate_crowd(engine, snap, mix, initial, [], band, 4)
    assert result is not None
    tracks, residual = result
    assert {c.speaker_id for c in tracks} == set("abcd")
    for c in tracks:
        assert np.corrcoef(c.audio, refs["abcd".index(c.speaker_id)])[0, 1] > 0.999
    np.testing.assert_allclose(sum(c.audio for c in tracks) + residual, mix, atol=1e-7)
    protected = replace(tracks[0], speaker_id="previous")
    assert recover_rate_crowd(engine, snap, mix, initial, [protected], band, 4) is None
    swapped = replace(tracks[0], speaker_id=tracks[1].speaker_id)
    assert recover_rate_crowd(engine, snap, mix, initial, [swapped], band, 4) is None
    held = type(snap)(4, tuple((r, v) for r, v in snap.profiles if r["id"] != "d"))
    engine._stem_identity_views = lambda c: np.stack([c.embedding, c.embedding])
    # The c+d mask can claim c when d is absent. Retirement of this mixed
    # channel leaves too few independently verified voices to accept a tail.
    assert recover_rate_crowd(engine, held, mix, initial, [], band, 4) is None
    open_mix = mix + refs[0]
    open_masks = masks(engine, open_mix, band, alternate=False)
    result = recover_rate_crowd(engine, held, open_mix, open_masks, [], band, 4)
    assert result is not None
    tracks, residual = result
    anonymous = next(c for c in tracks if c.speaker_id is None)
    assert {c.speaker_id for c in tracks} == {"a", "b", "c", None}
    assert "gallery:anonymous_remainder" in anonymous.origins
    assert np.corrcoef(anonymous.audio, refs[3])[0, 1] > 0.999
    np.testing.assert_allclose(
        sum(c.audio for c in tracks) + residual, open_mix, atol=1e-7
    )
    engine._stem_identity_views = lambda c: np.stack([c.embedding, np.eye(4)[0]])
    assert recover_rate_crowd(engine, held, open_mix, open_masks, [], band, 4) is None
    monkeypatch.setattr(
        "bvr.decomposer.gallery_rate.rate_masks", lambda *a, **k: [track(mix, "failed")]
    )
    assert recover_rate_crowd(engine, snap, mix, initial, [], band, 4) is None
