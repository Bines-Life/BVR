"""从混音生成默认工程，在导出后检查弱声、背景和已有的说话人轨。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import si_sdr

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def engine():
    if not os.getenv("BVR_DIALOGUE_46"):
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    pytest.importorskip("speechbrain")
    return Decomposer(DecompositionConfig(auto_download=False, num_threads=2))


@pytest.mark.parametrize(
    ("case", "floors"),
    [
        ("BVR-009", [7.0]),  # 较大底噪下的中文独白
        ("BVR-015", [12.0, 5.0]),  # 两人音量不均
        ("BVR-038", [8.0, 16.0, 12.0]),  # 三人交错发言
    ],
)
def test_default_export_preserves_each_voice_and_background(
    engine, case, floors, tmp_path
):
    folder = Path(os.environ["BVR_DIALOGUE_46"]) / "cases" / case
    project = engine.decompose(folder / "mix.wav", tmp_path)
    tracks = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert len(tracks) == project.metadata["speakers_extracted"] == len(floors)
    outputs = [sf.read(tmp_path / t.file)[0] for t in tracks]
    refs = [sf.read(p)[0] for p in sorted(folder.glob("ref-*.wav"))]
    scores = np.array([[si_sdr(x, y) for x in outputs] for y in refs])
    i, j = linear_sum_assignment(scores, maximize=True)
    assert np.all(scores[i, j] >= floors), scores
    background = sf.read(tmp_path / "tracks" / "background.wav")[0]
    other = [
        sf.read(tmp_path / t.file)[0]
        for t in project.tracks
        if t.kind == TrackKind.MUSIC_VOCALS
    ]
    np.testing.assert_allclose(
        sum(outputs) + sum(other) + background,
        sf.read(folder / "mix.wav")[0],
        atol=1e-6,
    )
    if len(floors) == 1:
        assert project.metadata["background_reduction_applied"]
        assert "gtcrn" in tracks[0].models
        assert "voxlock" not in project.models
        assert si_sdr(background, sf.read(folder / "background.wav")[0]) > 1
    else:
        assert any(
            "sepformer:overlap_complement" in note for t in tracks for note in t.notes
        )
