from pathlib import Path

import numpy as np


def test_meeting_score_counts_duplicates_missing_speakers_and_false_solos(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from ami_meeting_trials import activity_metrics

    labels = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=bool)
    voices = np.repeat(labels, 320, axis=1).astype("float32") * 0.1
    mix = voices.sum(0)
    assert activity_metrics(mix, voices[::-1], labels)["solo_macro_f1"] == 1
    dup = activity_metrics(mix, [mix, mix], labels)
    assert dup["solo_macro_f1"] == 0 and dup["overlap_count_agreement"] == 1
    assert activity_metrics(mix, [], labels)["solo_macro_f1"] == 0
    bad = voices.copy()
    bad[1, -320:] = 0.1
    assert 0 < activity_metrics(mix, bad, labels)["solo_macro_f1"] < 1
