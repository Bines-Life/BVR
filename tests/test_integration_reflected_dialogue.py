"""被孤立歌声误报掩盖的双人对白，以及真正带配乐的单人录音。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.decomposer.reflected_dialogue import ORIGIN
from bvr.evaluation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    "case, speakers", [("BVR-019", -1), ("BVR-019", 2), ("BVR-004", -1)]
)
def test_reflected_speech_distinct_from_music(tmp_path, case, speakers):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    source = Path(root) / "cases" / case
    e = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2, num_speakers=speakers)
    )
    p = e.decompose(source / "mix.wav", tmp_path)
    speech = [t for t in p.tracks if t.kind == TrackKind.SPEECH]
    refs = [sf.read(f)[0] for f in sorted(source.glob("ref-*.wav"))]
    assert len(speech) == len(refs) == p.metadata["speakers_extracted"]
    assert not any(t.kind == TrackKind.MUSIC_VOCALS for t in p.tracks)
    reflected = case == "BVR-019"
    assert (p.metadata["separation_route"] == ORIGIN) == reflected
    assert any(t.kind == TrackKind.MUSIC for t in p.tracks) == (not reflected)
    if reflected:
        assert all(
            {
                "sepformer-libri3mix",
                "convtasnet-libri2mix-16k",
                "spleeter",
                "pyannote-segmentation-3.0",
                "audio-tagger",
                "eres2net_base",
                "wespeaker_en_r34_lm",
            }
            <= set(t.models)
            and any(ORIGIN in note for note in t.notes)
            for t in speech
        )
        scores = np.array(
            [
                [si_sdr(sf.read(tmp_path / t.file)[0], ref) for t in speech]
                for ref in refs
            ]
        )
        rows, cols = linear_sum_assignment(scores, maximize=True)
        assert scores[rows, cols].min() > 7
        assert scores[rows, cols].max() > 9
    total = sum(
        sf.read(tmp_path / t.file)[0]
        for t in p.tracks
        if t.kind in (TrackKind.SPEECH, TrackKind.BACKGROUND)
    )
    np.testing.assert_allclose(total, sf.read(tmp_path / "master.wav")[0], atol=1e-6)
