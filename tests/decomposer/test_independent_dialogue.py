"""Unknown speaker counts require stable waveforms, not stable separator slot indices."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from bvr import DecompositionConfig, EngineConfig
from bvr.decomposer.guide_coverage import accounted_speech, coverage
from bvr.decomposer.program_windows import independent_dialogue
from bvr.decomposer.shift_consensus import one_dominant_stream, stable_groups
from bvr.decomposer.solo_position import solo_positions
from bvr.decomposer.types import _SpeechCandidate


def track(x, slot, rate):
    return _SpeechCandidate(
        x, ((0, len(x) / rate, 0.9),), np.eye(3)[slot], 0.9, ("test",)
    )


def test_reassembles_one_split_speaker_across_incompatible_slots():
    rate = 1000
    a, b = np.random.default_rng(90).normal(0, 0.08, (2, 10 * rate)).astype("float32")
    mix = a + b
    views = [
        np.stack(g)
        for g in [
            (0.41 * a, b, 0.59 * a),
            (a, 0.6 * b, 0.4 * b),
            (0.52 * b, a, 0.48 * b),
        ]
    ]
    assert not stable_groups(views, mix, 3, rate)
    assert not one_dominant_stream(views, mix)
    pair = stable_groups(views, mix, 2, rate)[0]
    np.testing.assert_allclose(pair, (b, a), atol=1e-7)


def test_local_swap_vetoes_good_whole_track_correlations():
    rate = 1000
    a, b, c = (
        np.random.default_rng(98).normal(0, 0.05, (3, 10 * rate)).astype("float32")
    )
    base = np.stack((a, b, c))
    changed = base.copy()
    changed[:2, rate : rate + 400] = base[[1, 0], rate : rate + 400]
    assert np.corrcoef(a, changed[0])[0, 1] > 0.9
    assert not stable_groups([base, changed, base], a + b + c, 3, rate)
    assert one_dominant_stream(
        [np.stack((a, 0.01 * a, 0 * a)), np.stack((0 * a, a, 0.01 * a))], a
    )


def test_mixed_guides_can_be_explained_but_neither_words_nor_song_may_disappear():
    r = 2000
    a, b, s, bed = (
        np.random.default_rng(99).normal(0, 0.1, (4, 4 * r)).astype("float32")
    )
    mixed = a + b
    pair = [track(a, 0, r), track(b, 1, r)]
    assert coverage(mixed, pair, s, bed, [(0, 4)], r)
    assert not coverage(
        mixed[:],
        [pair[0], track(np.where(np.arange(len(b)) < 2 * r, b, 0), 1, r)],
        s,
        bed,
        [(0, 4)],
        r,
    )
    assert not coverage(s, pair, s, bed, [(0, 4)], r)
    assert coverage(a + s, pair, s, bed, [(0, 4)], r, old_song=True)
    assert not coverage(a + s, pair, np.zeros_like(s), bed, [(0, 4)], r, old_song=True)


def test_solo_background_locates_a_fixed_talker_but_rejects_position_changes():
    r = 8000
    a, b = np.random.default_rng(100).normal(0, 0.1, (2, 5 * r))
    a[:r] = 0
    side = 0.65 * a - 0.35 * b
    np.testing.assert_allclose(
        solo_positions(a + b, side, r), (-0.35, 0.65), atol=0.035
    )
    side[3 * r :] -= 0.55 * a[3 * r :]
    assert solo_positions(a + b, side, r) is None
    assert solo_positions(b, -0.35 * b, r) is None


def test_adjacent_blind_windows_follow_people_when_the_slot_numbers_swap(monkeypatch):
    r = 1000
    a, b = np.random.default_rng(135).normal(0, 0.05, (2, 18 * r)).astype("float32")
    x = a + b
    starts = {sample: i for i, sample in enumerate(x)}
    cfg = SimpleNamespace(
        sample_rate=r, config=DecompositionConfig(), _engine_config=EngineConfig()
    )
    seq = []

    def window(_, clip):
        i = starts[clip[0]]
        sl = slice(i, i + len(clip))
        seq.append(i)
        pair = [track(a[sl], 0, r), track(b[sl], 1, r)]
        return pair if len(seq) % 2 else pair[::-1]

    monkeypatch.setattr("bvr.decomposer.program_windows.independent_window", window)
    out = independent_dialogue(cfg, x)
    assert out is not None and len(out) == 2 and len(seq) > 1
    for z, src in zip(out, (a, b), strict=True):
        np.testing.assert_allclose(z.audio, src, atol=1e-7)
        assert z.clips == ((0, 18, 0.9),)

    def unverified_return(_, clip):
        i = starts[clip[0]]
        sl = slice(i, i + len(clip))
        seq.append(i)
        pair = [track(a[sl], 0, r), track(b[sl], 1, r)]
        return pair[:1] if len(seq) == 2 else pair

    seq.clear()
    monkeypatch.setattr(
        "bvr.decomposer.program_windows.independent_window", unverified_return
    )
    assert independent_dialogue(cfg, x) is None


def test_registered_voice_cannot_be_retained_by_moving_its_name_to_the_other_stem():
    r = 1000
    a, b = np.random.default_rng(145).normal(0, 0.1, (2, 4 * r)).astype("float32")
    first, second = [
        replace(track(z, i, r), speaker_id=name)
        for i, (z, name) in enumerate(((a, "left"), (b, "right")))
    ]
    zero = np.zeros_like(a)
    assert accounted_speech([first, second], [second, first], zero, zero, r)
    assert not accounted_speech(
        [first, second],
        [replace(first, speaker_id="right"), replace(second, speaker_id="left")],
        zero,
        zero,
        r,
    )
