"""以未知人数从原始混音复跑，参考轨只用于输出后的整段一一匹配。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.decomposer.solo_turns import ECHO_TURN_ORIGIN, ORIGIN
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


@pytest.mark.integration
@pytest.mark.parametrize(("case", "people"), [("BVR-012", 2), ("BVR-042", 3)])
def test_different_reflections_preserve_each_original_turn(case, people, tmp_path):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    pytest.importorskip("speechbrain")
    folder = Path(root) / "cases" / case
    engine = Decomposer(DecompositionConfig(auto_download=False, num_threads=2))
    if not engine._has_identity_models():
        pytest.skip("requires both speaker identity models")
    project = engine.decompose(folder / "mix.wav", tmp_path)
    assert project.metadata["separation_route"] == ORIGIN
    tracks = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert len(tracks) == people
    assert all(
        "sepformer-libri3mix" in t.models
        and any(ECHO_TURN_ORIGIN in n for n in t.notes)
        for t in tracks
    )
    refs = [sf.read(p)[0] for p in sorted(folder.glob("ref-*.wav"))]
    waves = [sf.read(tmp_path / t.file)[0] for t in tracks]
    scores = np.array([[si_sdr(y, ref) for y in waves] for ref in refs])
    assert scores[linear_sum_assignment(scores, maximize=True)].min() > 20, scores
    background = sf.read(tmp_path / "tracks" / "background.wav")[0]
    np.testing.assert_allclose(
        sum(waves) + background, sf.read(folder / "mix.wav")[0], atol=1e-6
    )
