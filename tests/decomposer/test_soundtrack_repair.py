"""Waveform changes must be supported by the mixture as well as the vocal stem."""

from __future__ import annotations

import numpy as np

from bvr.decomposer.soundtrack_pair import competing_song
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
