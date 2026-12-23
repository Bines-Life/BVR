"""End-to-end four-speaker regressions; references never enter decomposition."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene", ["four-short", "four-full", "four-quiet", "three-fragmented"]
)
def test_unknown_count_four_dialogue(tmp_path, scene):
    root = os.environ.get("BVR_REMIX_TRIPLET_FIXTURES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires fragment_remixes.py --triplets and installed separation models"
        )
    q = Path(root) / scene
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    mix, rate = sf.read(q / "mix.wav", dtype="float32")
    tl = engine.decompose((mix, rate), tmp_path / "project")
    tracks = [
        tmp_path / "project" / t.file for t in tl.tracks if t.kind is TrackKind.SPEECH
    ]
    route = tl.metadata["separation_route"]
    if scene == "four-quiet":
        assert (
            route != "mono:verified_four_speakers"
        )  # Weak proposals disagree about one voice.
        return
    if scene == "three-fragmented":
        assert route == "mono:verified_fragment_remix" and len(tracks) == 3
        return
    assert len(tracks) == 4 and route == "mono:verified_four_speakers"
    refs = [sf.read(p, dtype="float32")[0] for p in sorted(q.glob("speech_*.wav"))]
    waves = [sf.read(p, dtype="float32")[0] for p in tracks]
    matrix = np.asarray([[si_sdr(v, r) for v in waves] for r in refs])
    ids, slots = linear_sum_assignment(-matrix)
    assert np.min(matrix[ids, slots]) > 8 and np.min(matrix[ids[:3], slots[:3]]) > 10
    if scene == "four-short":
        # No loud output carrying somebody else's speech before or after the interjection.
        active = np.flatnonzero(refs[3])
        span = slice(active[0], active[-1] + 1)
        short = waves[slots[3]]
        assert si_sdr(short[span], refs[3][span]) > 8
        assert np.sum(short[span] ** 2) > 0.99 * np.sum(short**2)
