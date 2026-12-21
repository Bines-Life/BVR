from pathlib import Path

import numpy as np


def test_unmatched_speakers_and_unrelated_headsets_are_not_silently_scored(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from score_ami_microphones import microphone_scores

    rng = np.random.default_rng(8)
    n = 64000
    u, v = rng.normal(0, 0.1, (2, n))
    a = np.arange(n) < 48000
    b = np.arange(n) > 16000
    u *= a
    v *= b
    mix = u + 0.6 * v
    m = {"A": (u, a), "B": (v, b)}
    assert not microphone_scores(mix, [mix], ["A"], m)["usable"]
    unrelated = {**m, "B": (rng.normal(0, 0.1, n) * b, b)}
    assert not microphone_scores(mix, [mix], ["A", "B"], unrelated)["usable"]
    result = microphone_scores(mix, [u], ["B", "A"], m)
    assert result["usable"] and result["people"]["B"] is None
    assert result["people"]["A"]["overlap_si_sdr"] > 50
