"""Counterexamples where four nonempty proposal slots must not be published."""

import numpy as np

from bvr.decomposer.four_activity import _pairs_supported, explains


def test_overlap_from_two_other_people_cannot_validate_a_duplicate_slot():
    rate = 16000
    t = np.arange(2 * rate) / rate
    waves = np.sin(2 * np.pi * np.array([130, 180, 230, 130])[:, None] * t)
    centers = np.arange(160, 2 * rate, 320)
    labels = np.zeros((11, len(centers), 3), dtype=bool)
    labels[:, :, 0] = True
    labels[0, :, 1] = True  # The untouched mixture contains overlapping speech.
    labels[5:, :, 1] = True
    labels[7, :, 1] = False  # Pair (0, 3) contains just one audible reader.
    assert not _pairs_supported(waves, labels, centers, 0.02, rate)


def test_silence_outside_a_brief_takeover_is_not_evidence_of_overlap():
    rate = 16000
    t = np.arange(2 * rate) / rate
    waves = np.sin(2 * np.pi * np.array([130, 180, 230, 310])[:, None] * t)
    waves[0, rate:] = 0
    waves[3, :rate] = 0
    centers = np.arange(160, 2 * rate, 320)
    # Deliberately optimistic segmenter decisions. The actual tracks disagree.
    labels = np.ones((11, len(centers), 2), dtype=bool)
    labels[1:5, :, 1] = False
    assert not _pairs_supported(waves, labels, centers, 0.02, rate)


def test_local_loss_in_a_quiet_turn_vetoes_good_global_reconstruction():
    rate = 16000
    x = np.ones(4 * rate, dtype=np.float32)
    x[-rate // 2 :] = 0.15
    z = x.copy()
    z[-rate // 2 :] = 0
    assert np.linalg.norm(x - z) < 0.10 * np.linalg.norm(x)
    assert not explains(x, z[None], rate)
