"""Do not spend a fourth sound to complete the spectrum of three known voices."""

from itertools import cycle

import numpy as np

from bvr.decomposer.band_ownership import supported_bands
from bvr.decomposer.wideband_merge import _loses_phrase
from bvr.separation.wideband import WidebandSeparator


def test_contested_high_sound_remains_in_residual_while_owned_consonant_is_kept():
    rate = 16000
    t = np.arange(2 * rate) / rate

    def tone(freq, gain):
        return (gain * np.sin(2 * np.pi * freq * t)).astype("float32")

    low = np.stack([tone(f, 0.12) for f in (600, 900, 1300)])
    own, outsider = tone(5100, 0.03), tone(6550, 0.04)
    mix = low.sum(axis=0) + own + outsider
    permutations = cycle(([2, 0, 1], [1, 2, 0], [1, 0, 2]))

    class Witness:
        def separate(self, x):
            active = [i for i, s in enumerate(low) if x @ s > 0.6 * (s @ s)]
            assert abs(x @ outsider / (outsider @ outsider) - 1) < 0.01
            outputs = np.zeros_like(low)
            outputs[active] = low[active]
            outputs[1] += own
            # The full mixture produces a plausible but wrong third-party
            # attribution; with a voice removed, the free output takes it.
            free = [i for i in range(3) if i not in active]
            outputs[free[0] if free else 0] += outsider
            return outputs[next(permutations)]

    signals = supported_bands(mix, list(low), Witness(), rate)
    assert signals is not None
    assert np.max(np.abs(signals @ outsider) / (outsider @ outsider)) < 0.03
    assert (signals[1] @ own) / (own @ own) > 0.95
    residual = mix - signals.sum(axis=0)
    assert (residual @ outsider) / (outsider @ outsider) > 0.95


def test_older_offline_cache_needs_no_model_or_torch_import(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not try to download offline")

    monkeypatch.setattr("bvr.models.sync._download_asset", fail)
    witness = WidebandSeparator(tmp_path, download=False)
    assert not witness.available
    assert witness.separate(np.zeros(32000, dtype="float32")) is None
    assert not witness.available


def test_residual_change_checks_local_voice_loss_even_when_total_energy_is_small():
    rate = 16000
    t = np.arange(rate * 4) / rate
    voice = np.sin(2 * np.pi * 500 * t).astype("float32")
    change = np.zeros_like(voice)
    # Losing part of one syllable should veto a split even if an unrelated
    # signal of the same level would not.
    phrase = slice(rate, rate + rate // 4)
    change[phrase] = 0.25 * np.sin(2 * np.pi * 1400 * t[phrase])
    assert not _loses_phrase(change, [voice], rate)
    change[phrase] = 0.25 * voice[phrase]
    assert _loses_phrase(change, [voice], rate)
