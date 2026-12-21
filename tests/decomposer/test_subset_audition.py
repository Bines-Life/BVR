"""Try to pass off unchanged energy and a local swap as stable ownership."""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.subset_audition import corroborated_pairs


class Oracle:
    """Return the reference waveforms audible in a query, in varying slot order."""

    def __init__(self, voices, size, duplicate=False):
        self.voices = voices
        self.size = size
        self.duplicate = duplicate

    def separate(self, query):
        gains = np.linalg.lstsq(self.voices.T, query, rcond=None)[0]
        ids = np.argsort(abs(gains))[-self.size :]
        out = self.voices[ids] * gains[ids, None]
        if self.duplicate:
            out[-1] = out[0]
        return out


@pytest.mark.parametrize("damage", [None, "half", "syllable", "duplicate", "one-model"])
def test_pairs_need_local_ownership_and_two_independent_models(damage):
    sr = 16000
    rng = np.random.default_rng(29)
    voices = rng.normal(0, 0.1, size=(4, 2 * sr + 911)).astype("float32")
    mix = voices.sum(axis=0)
    claimed = voices.copy()
    if damage in ("half", "syllable"):
        start = len(mix) // 2
        stop = start + sr // 3 if damage == "syllable" else len(mix)
        claimed[[1, 2], start:stop] = voices[[2, 1], start:stop]
        np.testing.assert_allclose(claimed.sum(0), mix, atol=1e-7)
    if damage == "duplicate":
        claimed[1] = claimed[2] = (voices[1] + voices[2]) / 2
    pair = Oracle(voices, 2)
    tri = Oracle(voices, 3, duplicate=damage == "one-model")
    assert corroborated_pairs(mix, claimed, pair, tri, tri, sr) == (damage is None)


def test_unavailable_optional_models_do_not_change_the_export(tmp_path):
    from bvr import DecompositionConfig
    from bvr.decomposer.subset_recovery import recover_subsets
    from bvr.separation.wideband import WidebandSeparator

    engine = SimpleNamespace(
        config=DecompositionConfig(),
        sample_rate=16000,
        _music_first_state=None,
        _diarizer=object(),
        _semantic=object(),
        _blind_separator=object(),
        _pair_separator=WidebandSeparator(tmp_path, False, sources=2),
    )
    assert (
        recover_subsets(
            engine,
            np.zeros(32000),
            [SimpleNamespace(speaker_id=None, identity_ambiguous=False)],
        )
        is None
    )


def test_ordinary_unknown_count_does_not_run_extra_models(monkeypatch):
    from bvr import DecompositionConfig
    from bvr.decomposer import mono_consensus

    monkeypatch.setattr(mono_consensus, "_recover_sources", lambda *args: None)
    monkeypatch.setattr(
        mono_consensus,
        "recover_subsets",
        lambda *args: pytest.fail("crowded search was not requested"),
    )
    engine = SimpleNamespace(config=DecompositionConfig())
    x = np.ones(32000, dtype="float32")
    assert mono_consensus.recover_mono(engine, x, [object()], x) is None
