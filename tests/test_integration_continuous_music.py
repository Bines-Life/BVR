"""验证配乐下持续重叠的对白与真实三人反例。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.decomposer.continuous_music import ORIGIN
from bvr.evaluation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("key,count", [("BVR-014", 2), ("BVR-044", 3)])
def test_continuous_overlap_preserves_real_speakers(tmp_path, key, count):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    source = Path(root) / "cases" / key
    engine = Decomposer(DecompositionConfig(auto_download=False, num_threads=2))
    project = engine.decompose(source / "mix.wav", tmp_path)
    speech = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert len(speech) == count == project.metadata["speakers_extracted"]
    assert all(any(ORIGIN in n for n in t.notes) == (count == 2) for t in speech)
    if count == 2:
        assert all(
            {
                "sepformer-libri3mix",
                "convtasnet-libri3mix-16k",
                "eres2net_base",
                "wespeaker_en_r34_lm",
            }
            <= set(t.models)
            for t in speech
        )
        assert project.metadata["music_first_unresolved_overlap"] is False
        refs = [sf.read(p)[0] for p in sorted(source.glob("ref-*.wav"))]
        matrix = np.array(
            [
                [si_sdr(sf.read(tmp_path / t.file)[0], ref) for t in speech]
                for ref in refs
            ]
        )
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        assert matrix[rows, cols].min() > 9.0
        (music,) = [t for t in project.tracks if t.kind == TrackKind.MUSIC]
        assert (
            si_sdr(
                sf.read(tmp_path / music.file)[0], sf.read(source / "background.wav")[0]
            )
            > 9.0
        )
    total = sum(
        sf.read(tmp_path / t.file)[0]
        for t in project.tracks
        if t.kind in (TrackKind.SPEECH, TrackKind.MUSIC_VOCALS, TrackKind.BACKGROUND)
    )
    np.testing.assert_allclose(total, sf.read(tmp_path / "master.wav")[0], atol=1e-6)
