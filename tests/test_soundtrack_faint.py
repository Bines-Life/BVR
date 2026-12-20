"""Independent anchors must agree; a shared speech estimate must also be in the residual."""

import numpy as np

from bvr.decomposer.soundtrack_faint import _matched_lane, _shared_residual


def test_reject_lane_swap_or_duplicate_across_anchors():
    rng = np.random.default_rng(19)
    speaker, rival = rng.standard_normal((2, 2000)).astype("float32")
    left, right = slice(0, 800), slice(1200, 2000)
    assert _matched_lane([rival, speaker], speaker, [left, right]) is speaker
    assert _matched_lane([0.01 * speaker, speaker], speaker, [left, right]) is speaker
    swapped = [z.copy() for z in (speaker, rival)]
    swapped[0][right], swapped[1][right] = rival[right], speaker[right]
    assert _matched_lane(swapped, speaker, [left, right]) is None
    assert _matched_lane([speaker, 0.8 * speaker], speaker, [left, right]) is None


def test_only_the_shared_in_phase_component_can_move_from_background():
    t = np.arange(16000) / 16000
    wave = lambda f: (0.1 * np.sin(2 * np.pi * f * t)).astype("float32")
    speech, bed, wrong = map(wave, (500, 1500, 2900))
    prior = 0.25 * speech
    bg = 0.75 * speech + bed + wrong
    move = _shared_residual(speech + wrong, speech - wrong, prior, bg)
    gains = np.linalg.lstsq(np.stack([speech, bed, wrong], axis=1), move, rcond=None)[0]
    assert 0.68 < gains[0] < 0.80 and np.max(abs(gains[1:])) < 0.01
    absent = _shared_residual(speech, speech, prior, bed)
    assert np.linalg.norm(absent) < 0.015 * np.linalg.norm(bed)
