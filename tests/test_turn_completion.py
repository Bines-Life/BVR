from types import SimpleNamespace

import numpy as np

from bvr.decomposer.soundtrack_completion import _gaps, complete_owned_turn
from bvr.decomposer.turn_completion_filter import compatible_vocal_image


def test_confirmed_intersection_excludes_a_different_track_or_song():
    turn = SimpleNamespace(start=1, end=2.8, speaker=0)
    clips = [(1.2, 1.6, 0.9), (1.9, 2.35, 0.9)]
    src = SimpleNamespace(clips=clips)
    confirmed = [(1.18, 1.62), (1.91, 2.4)]

    def gaps(tracks, confirmed, turns=(turn,), blocked=()):
        return list(_gaps(tracks, confirmed, turns, blocked, 5))

    [(owner, _, _, anchors, spans)] = gaps([src], confirmed)
    assert owner == 0 and anchors == [(1.2, 1.6), (1.91, 2.35)]
    assert (2.35, 2.8) in spans
    assert not gaps([src], [(1.2, 1.6), (2.3, 2.7)])
    assert not gaps([src], confirmed, blocked=[(2.5, 3)])
    assert not gaps([src, SimpleNamespace(clips=[(2.6, 2.61, 0.5)])], confirmed)
    assert not gaps(
        [src], confirmed, [turn, SimpleNamespace(start=2.4, end=2.7, speaker=1)]
    )


def test_single_track_with_a_pause_does_not_trigger_a_model_or_create_a_speaker():
    mix = np.zeros(48000, np.float32)
    original = [SimpleNamespace(clips=((0, 0.6, 0.9), (1.0, 1.4, 0.9)))]
    background = np.ones_like(mix)
    tracks, bg, new = complete_owned_turn(
        SimpleNamespace(sample_rate=16000),
        mix,
        original,
        background,
        [(0, 0.6), (1, 1.4)],
        [],
    )
    assert tracks is original and bg is background and not new


def test_higher_energy_earlier_in_a_word_must_not_hide_a_later_vocal_intruder():
    rate = 16000
    t = np.arange(rate) / rate
    target = np.sin(2 * np.pi * 400 * t).astype("float32")
    target[3 * rate // 4 :] *= 0.3
    rival = np.sin(2 * np.pi * 930 * t).astype("float32") * 0.8
    rival[: 3 * rate // 4] = 0
    bed = 0.2 * np.sin(2 * np.pi * 170 * t).astype("float32")

    def check(dry):
        engine = SimpleNamespace(
            sample_rate=rate, _music=SimpleNamespace(separate=lambda mix, r: (dry, bed))
        )
        return compatible_vocal_image(engine, dry + bed, 0, target)

    assert check(target)
    combined = target + rival
    assert (
        float(combined @ target) / (np.linalg.norm(combined) * np.linalg.norm(target))
        > 0.83
    )
    assert not check(combined)


def test_voiced_mask_attenuates_an_off_pitch_source_without_generating_a_tone():
    from bvr.decomposer.voiced_residual import sustained_voice

    rate = 16000
    t = np.arange(2400) / rate
    # Slowly moving pitch (about 190–198 Hz); the independent rival does not
    # share its harmonics. A stationary-frequency notch would miss a glide.
    phase = 2 * np.pi * (190 * t + 25 * t * t)
    voice = sum(np.sin(i * phase) / i for i in (1, 2, 3, 4)).astype("float32")
    rival = np.sin(2 * np.pi * 307 * t).astype("float32")
    wave = sustained_voice(voice + 0.18 * rival, rate)
    gain = np.linalg.lstsq(np.stack((voice, rival), 1), wave, rcond=None)[0]
    assert gain[0] > 0.70 and abs(gain[1]) < 0.03
    noise = np.random.default_rng(37).standard_normal(len(t)).astype("float32")
    assert not np.any(sustained_voice(noise, rate))
