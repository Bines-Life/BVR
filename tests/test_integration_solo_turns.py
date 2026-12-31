"""以未知人数从原始混音复跑，参考轨只用于输出后的整段一一匹配。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.decomposer.solo_turns import ORIGIN
from bvr.evaluation.separation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("case", ["TURN-EN-TRIO-SIMILAR", "TURN-ZH-5-SIMILAR"])
def test_similar_voices_return_to_their_tracks_without_sepformer(case, tmp_path):
    root = os.getenv("BVR_TURNS")
    if not root:
        pytest.skip("set BVR_TURNS to a prepared BVR-Turns corpus")
    source = Path(root) / "cases" / case
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False,
            single="speech",
            enable_blind_speaker_separation=False,
            enable_target_extraction=False,
        )
    )
    project = engine.decompose(source / "mix.wav", tmp_path)
    assert project.metadata["separation_route"] == ORIGIN
    refs = [sf.read(p)[0] for p in sorted(source.glob("ref-*.wav"))]
    outputs = [
        sf.read(tmp_path / t.file)[0]
        for t in project.tracks
        if t.kind == TrackKind.SPEECH
    ]
    assert len(outputs) == len(refs) == project.metadata["speakers_extracted"]
    matrix = np.array([[si_sdr(y, ref) for y in outputs] for ref in refs])
    i, j = linear_sum_assignment(matrix, maximize=True)
    assert matrix[i, j].min() > 15, matrix
    mix = sf.read(tmp_path / "master.wav")[0]
    total = sum(
        sf.read(tmp_path / t.file)[0]
        for t in project.tracks
        if t.kind != TrackKind.MASTER
    )
    np.testing.assert_allclose(total, mix, atol=1e-6)
