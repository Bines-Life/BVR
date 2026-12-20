"""Waveform changes must be supported by the mixture as well as the vocal stem."""

from __future__ import annotations

import numpy as np

from bvr.decomposer.soundtrack_pair import competing_song
from bvr.decomposer.soundtrack_repeat import _shared_bins
from bvr.decomposer.soundtrack_residual import restore_projection


def test_residual_copy_is_removed_without_adding_a_second_voice():
    rate = 16000
    rng = np.random.default_rng(9)
    a = rng.normal(0, 0.07, 2 * rate).astype("float32")
    b = rng.normal(0, 0.008, len(a)).astype("float32")
    guide = a * 0.8
    delta = restore_projection(a + b, a + b, guide, rate)
    assert delta is not None and np.linalg.norm(
        a - guide - delta
    ) < 0.4 * np.linalg.norm(a - guide)
    assert abs(delta @ b) / (np.linalg.norm(delta) * np.linalg.norm(b)) < 0.03
    # An attenuated copy in the vocal estimate is not evidence of one in the
    # real background when the original mix supports the guide's existing gain.
    assert restore_projection(a, guide, guide, rate) is None


def test_transferring_singer_preserves_a_short_word_on_the_same_guide():
    r = 16000
    t = np.arange(r) / r
    word = (np.sin(2 * np.pi * 380 * t) * ((t > 0.4) & (t < 0.55))).astype("float32")
    singer = (np.sin(2 * np.pi * 890 * t) * 0.35).astype("float32")
    guide = word + singer
    moved = competing_song(guide, word, singer)
    kept = guide - moved
    assert np.linalg.norm(kept - word) < 0.05 * np.linalg.norm(word)
    assert np.linalg.norm(moved - singer) < 0.05 * np.linalg.norm(singer)


def test_second_pass_moves_repeated_speech_only_inside_existing_support():
    r = 16000
    t = np.arange(2 * r) / r
    phrase = (
        0.15 * np.sin(2 * np.pi * (440 * t + 31 * t * t)) * (t > 0.4) * (t < 1.4)
    ).astype("float32")
    sung = (0.09 * np.sin(2 * np.pi * 1170 * t)).astype("float32")
    prior = 0.75 * phrase
    remaining = 0.25 * phrase + sung
    # The blind lane still leaks some singer. The independent residual contains both.
    shift = _shared_bins(0.25 * phrase + 0.35 * sung, remaining, prior)
    assert not np.any(shift[prior == 0])
    assert np.linalg.norm(remaining - shift - sung) < 0.15 * np.linalg.norm(
        0.25 * phrase
    )


def test_residual_dialogue_copy_leaves_a_simultaneous_competing_voice_in_song():
    from scipy.signal import lfilter

    from bvr.decomposer.soundtrack_copy import supported_copy

    rate = 16000
    t = np.arange(2 * rate) / rate
    rng = np.random.default_rng(31)

    def voice(pitch):
        breath = lfilter([0.15], [1, -0.85], rng.standard_normal(len(t)))
        phase = 2 * np.pi * (pitch * t + 8 * t**2)
        return (
            (np.sin(phase) + 0.35 * np.sin(phase * 2) + 0.25 * breath)
            * (0.6 + 0.3 * np.sin(7 * t))
        ).astype("float32")

    speaker, singer = voice(211), voice(615)
    bed = 0.18 * rng.normal(size=len(t)).astype("float32")
    prior = 0.6 * speaker
    suggestion = 0.4 * speaker + 0.16 * singer
    song = 0.4 * speaker + singer
    moved = supported_copy(suggestion, song, song + bed, prior, singer)
    gain = np.linalg.lstsq(np.stack((speaker, singer, bed), 1), moved, rcond=None)[0]
    assert gain[0] > 0.15 and abs(gain[1]) < 0.02
    # A matching guide or an estimate that contains the singer is insufficient
    # when the original mix and the residual no longer contain the spoken word.
    no_copy = supported_copy(suggestion, singer, singer + bed, prior, singer)
    assert np.linalg.norm(no_copy) < 0.025 * np.linalg.norm(singer)
    assert not np.any(supported_copy(singer, song, song + bed, prior, singer))
