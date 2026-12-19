"""Score the actual WAVs with one speaker assignment for the entire recording."""

import csv
import os
from itertools import islice
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import permutation_metrics, si_sdr


def export_case(tmp_path, count, row, env, stop=None):
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not os.environ.get(env):
        pytest.skip("requires pinned LibriMix fixtures and local separation models")
    root = Path(os.environ[env])
    with (root / f"libri{count}mix_test-clean.csv").open(newline="") as f:
        recipe = next(islice(csv.DictReader(f), row - 1, None))
    refs = []
    for i in range(1, count + 1):
        x, sr = sf.read(root / Path(recipe[f"source_{i}_path"]).name, dtype="float32")
        assert sr == 16000
        refs.append(x * float(recipe[f"source_{i}_gain"]))
    n = min(map(len, refs))
    if stop is not None:
        n = min(n, round(stop * sr))
    refs = [s[:n] for s in refs]
    gain = min(1, 0.85 / np.abs(sum(refs)).max())
    mix = sum(refs) * gain
    refs = [s * gain for s in refs]
    timeline = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, sr), tmp_path)
    tracks = [t for t in timeline.tracks if t.kind is TrackKind.SPEECH]
    assert timeline.metadata["speaker_count_estimated"] and len(tracks) == count

    def read(t):
        samples, rate = sf.read(tmp_path / t.file, dtype="float32")
        assert samples.shape == mix.shape and rate == sr
        return samples

    stems = [read(t) for t in tracks]
    order = permutation_metrics(mix, stems, refs, compute_audio_metrics=False)[-1]
    background = sum(
        (read(t) for t in timeline.tracks if t.kind is TrackKind.BACKGROUND),
        start=np.zeros_like(mix),
    )
    return mix, refs, tracks, stems, order, background


@pytest.mark.integration
@pytest.mark.parametrize(
    "count,row,env,floors",
    [
        (3, 19, "BVR_LIBRIMIX_HOLDOUT_TEST_SOURCES", (15, 10, 8)),
        (2, 30, "BVR_LIBRIMIX_EDGE_TEST_SOURCES", (16, 11)),
    ],
)
def test_unknown_count_preserves_each_overlapping_reader(
    tmp_path, count, row, env, floors
):
    mix, refs, tracks, stems, order, background = export_case(tmp_path, count, row, env)
    n, sr = len(mix), 16000
    power = (np.pad(refs, ((0, 0), (0, -n % 320))).reshape(count, -1, 320) ** 2).mean(
        axis=2
    )
    simultaneous = (
        (power > np.maximum(10**-5.5, power.max(axis=1, keepdims=True) * 10**-3.5))
        .all(axis=0)
        .repeat(320)[:n]
    )
    assert simultaneous.sum() > (1.8 if count == 3 else 4.8) * sr
    for i, ref, floor in zip(order, refs, floors, strict=True):
        assert si_sdr(stems[i], ref) > floor
        assert si_sdr(stems[i][simultaneous], ref[simultaneous]) > floor - 1
    assert np.linalg.norm(mix - sum(stems) - background) < 0.01 * np.linalg.norm(mix)
    if count == 3:
        owner = order[0]
        assert "voxlock" in tracks[owner].models
        assert len(tracks[owner].clips) == 2
        a, b = tracks[owner].clips
        assert a.end_ms <= 2900 and 3450 <= b.start_ms <= 3500 and b.end_ms == 3575
        assert not stems[owner][round(2.90 * sr) : round(3.45 * sr)].any()
        late = slice(round(3.48 * sr), n)
        assert si_sdr(stems[owner][late], refs[0][late]) > 15
        assert np.linalg.norm(background[late]) < 0.08 * np.linalg.norm(refs[0][late])


@pytest.mark.integration
def test_returning_reader_with_no_shared_voice_or_recording(tmp_path):
    # First natural return in recipe 32 under benchmarks/edge_returns.py.
    _, refs, tracks, stems, order, _ = export_case(
        tmp_path, 2, 32, "BVR_LIBRIMIX_EDGE_TEST_SOURCES", stop=3.88
    )
    owner, other = order[1], order[0]
    assert "voxlock" in tracks[owner].models
    assert si_sdr(stems[other], refs[0]) > 4
    assert si_sdr(stems[owner], refs[1]) > 6.5
    assert not stems[owner][round(3.31 * 16000) : round(3.77 * 16000)].any()
    event = slice(-1600, None)
    assert si_sdr(stems[owner][event], refs[1][event]) > 14
    assert np.linalg.norm(stems[owner][event]) > 0.8 * np.linalg.norm(refs[1][event])
