"""Frame counts alone do not establish that each file carries one person."""

import numpy as np

from bvr.decomposer.activity_evidence import _supports_sources


def test_rejects_turn_swap_and_duplicate_during_a_real_overlap():
    # The mix has a long real overlap; each proposed stem must keep one
    # local slot. Two successive voices on a file have zero self-overlap.
    labels = np.zeros((3, 240, 3), dtype=bool)
    labels[0, :, 0] = labels[0, 60:180, 1] = True
    labels[1, :, 2] = labels[2, 60:180, 0] = True
    assert _supports_sources(labels, 0.01, 2)
    swapped = labels.copy()
    swapped[1, 120:, 2] = False
    swapped[1, 120:, 1] = True
    assert not _supports_sources(swapped, 0.01, 2)
    # Two copies of the whole mix both contain the second person.
    labels[1:] = labels[0]
    assert not _supports_sources(labels, 0.01, 2)


def test_three_outputs_need_overlap_evidence_for_each_pair_at_the_same_times():
    labels = np.zeros((7, 220, 3), dtype=bool)
    labels[:, :, 0] = True
    labels[[0, 4, 5, 6], :160, 1] = True
    assert _supports_sources(labels, 0.01, 3)
    # Same amount of pair evidence, but most of it outside the original overlap.
    labels[6, :60, 1] = False
    labels[6, 160:, 1] = True
    assert not _supports_sources(labels, 0.01, 3)


def test_optional_overlap_check_cannot_erase_an_already_verified_pair(monkeypatch):
    from types import SimpleNamespace

    from bvr.decomposer import direct_sources as direct
    from bvr.errors import ModelError

    engine = SimpleNamespace(
        sample_rate=10, _diarizer=object(), config=SimpleNamespace(max_speakers=3)
    )
    mix = np.ones(40, dtype="float32")
    pair = [object(), object()]
    monkeypatch.setattr(direct, "separation_views", lambda *_: [mix])
    monkeypatch.setattr(direct, "independent_window", lambda *_, **kw: pair)
    monkeypatch.setattr(direct, "anchored_three", lambda *_: None)

    def unavailable(*args):
        raise ModelError("unavailable inference")

    monkeypatch.setattr(
        "bvr.decomposer.activity_evidence.stable_observations", unavailable
    )
    selected, _ = direct.direct_sources(engine, mix, [], 2)
    assert selected is pair
