"""A cue is evidence about a speaker, never a source of new words."""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.soundtrack_interjection import _bursts, _proposal, _view


def test_rejecting_one_burst_keeps_another_and_conserves_the_song(monkeypatch):
    from bvr.decomposer import interjection_identity as identity
    from bvr.decomposer.soundtrack_interjection import transfer_interjection
    from bvr.decomposer.types import _SpeechCandidate

    sr = 1000
    engine = SimpleNamespace(sample_rate=sr)
    word = np.zeros(sr, np.float32)
    word[100:300], word[600:800] = 0.25, -0.125
    # Both references rule out the first burst; the second reference recognizes
    # the second burst. Neither the rejected clip nor its audio may reach speech.
    monkeypatch.setattr(
        identity, "distinct_from_reader", lambda _, y, q: y[0] > 0 or q == 1
    )
    spans = identity.keep_reader_bursts(engine, word, [(0.1, 0.3), (0.6, 0.8)], [1, 2])
    silence = np.zeros(3 * sr, np.float32)
    track = _SpeechCandidate(silence, (), np.zeros(0), 0.8, ())
    song = np.full_like(silence, 0.5)
    new, moved = transfer_interjection(track, song, word, sr, 2 * sr, spans, sr)
    assert moved == [(1.6, 1.8)] and not np.any(new.audio[:1600])
    np.testing.assert_array_equal(new.audio[1600:1800], -0.125)
    np.testing.assert_array_equal(song + new.audio, 0.5)


def test_reference_cannot_leak_into_a_silent_center():
    rng = np.random.default_rng(21)
    rate, flank, width = 16000, 16800, 14400
    cue = rng.normal(0, 0.08, rate).astype("float32")
    source = np.zeros(2 * flank + width, "float32")
    source[:flank] = rng.normal(0, 0.02, flank)
    source[-flank:] = rng.normal(0, 0.02, flank)

    # Identity separator exposes exactly what was sent to it. Both model views
    # must contain the unchanged center, even with a loud, correlated cue.
    def separate(x):
        np.testing.assert_array_equal(x[flank:-flank], source[flank:-flank])
        assert np.linalg.norm(x[:flank] - source[:flank]) > 0.1
        return np.stack((x, np.zeros_like(x)))

    for second in (False, True):
        result = _view(
            SimpleNamespace(separate=separate), source, cue, flank, width, second
        )
        assert result is not None and not result.any()


def test_overlapping_context_never_reuses_the_disputed_utterance():
    def fail(_):
        raise AssertionError("the cue overlaps every available context window")

    sep = SimpleNamespace(separate=fail)
    engine = SimpleNamespace(sample_rate=16000, _pair_separator=sep, _wideband=sep)
    samples = np.ones(5 * 16000, dtype="float32")
    assert not _proposal(
        engine, samples, samples[:16000], 20000, 40000, 19000, 41000
    ).any()


def test_quiet_consonants_connect_to_a_short_burst_but_singing_is_not_a_burst():
    rate = 16000
    t = np.arange(2 * rate) / rate
    source = (0.08 * np.sin(2 * np.pi * 360 * t)).astype("float32")
    y = source * np.where(
        (t >= 0.6) & (t < 0.85), 0.8, np.where((t >= 0.54) & (t < 0.94), 0.12, 0.02)
    )
    ((lo, hi),) = _bursts(y, source, rate)
    assert 0.50 <= lo <= 0.55 and 0.93 <= hi <= 0.98
    assert not _bursts(-y, source, rate)
    assert not _bursts(0.8 * source, source, rate)
