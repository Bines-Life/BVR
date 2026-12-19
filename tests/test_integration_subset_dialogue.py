"""Blind export on public mixtures; references are read only after decomposition."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    "key,case",
    [
        ("BVR_FIFTH_EXTRA_FIXTURES", "68-four"),
        ("BVR_FIFTH_EXTRA_FIXTURES", "68-fifth"),
        ("BVR_CROWD_COUNT_FIXTURES", "b-single-echo"),
    ],
)
def test_unknown_count_subset_dialogue(tmp_path, key, case):
    root = os.environ.get(key)
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(f"requires {key} and the cached separation models")
    folder = Path(root) / case
    mix, rate = sf.read(folder / "mix.wav", dtype="float32")
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False, num_threads=4, refine_crowded_speech=True
        ),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    metadata = engine.decompose((mix, rate), tmp_path)
    tracks = [t for t in metadata.tracks if t.kind is TrackKind.SPEECH]
    if case.endswith("echo"):
        assert (
            len(tracks) == 1
            and metadata.metadata["separation_route"] != "mono:verified_subsets"
        )
        return
    refs = [sf.read(f, dtype="float32")[0] for f in sorted(folder.glob("speech_*.wav"))]
    outputs = [sf.read(tmp_path / t.file, dtype="float32")[0] for t in tracks]
    count = 4 if case == "68-four" else 5
    assert len(outputs) == len(refs) == count
    matrix = np.array([[si_sdr(y, ref) for y in outputs] for ref in refs])
    i, j = linear_sum_assignment(-matrix)
    assert min(matrix[i, j]) > 8
    # Score the same assignments where every voice is audible as well.
    width = round(0.02 * rate)
    activity = np.mean(
        np.pad(refs, ((0, 0), (0, -len(mix) % width))).reshape(count, -1, width) ** 2,
        axis=-1,
    )
    active = activity > np.maximum(
        10 ** (-55 / 10), activity.max(axis=1, keepdims=True) * 10 ** (-35 / 10)
    )
    together = np.repeat(active.all(0), width)[: len(mix)]
    assert together.sum() > 0.5 * rate
    assert (
        min(
            si_sdr(outputs[k][together], refs[idx][together])
            for idx, k in zip(i, j, strict=True)
        )
        > 5
    )
