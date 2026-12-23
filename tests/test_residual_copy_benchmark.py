"""Rollback controls for the offline Mandarin residual audition benchmark."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_a_repeated_copy_must_predict_disjoint_audio(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from residual_copy_mask import copy_estimate, held_out_coherence

    # Frames in the guard region overlap samples used by the query block;
    # agreement confined to those frames cannot support a correction.
    h = np.zeros((9, 48), np.complex64)
    h[:, 13:27] = 1
    assert not np.any(held_out_coherence(h, h)[:, 16:24])
    rng = np.random.default_rng(12)
    speaker, bed = rng.standard_normal((2, 16000)).astype("float32") * 0.04
    speaker[:1800] = 0
    assert copy_estimate(speaker, bed) is None
    assert copy_estimate(speaker, bed - speaker) is None
    # A weak copy of the same singer already contaminating the owner is not
    # enough if the background contains none of the owner voice.
    singer = rng.standard_normal(16000).astype("float32") * 0.04
    assert copy_estimate(speaker + 0.2 * singer, 0.8 * singer + bed) is None
    copy = copy_estimate(speaker, speaker + 0.35 * bed)
    assert copy is not None and not np.any(copy[:1800])
    assert np.dot(copy, speaker) > 0


def test_a_single_track_is_never_an_audition_candidate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_residual_preview import preview

    bg = np.ones(16000, np.float32)
    tracks = [object()]
    out, left, edits = preview(
        SimpleNamespace(_music_first_state=object()), bg, tracks, bg
    )
    assert out is tracks and left is bg and not edits
