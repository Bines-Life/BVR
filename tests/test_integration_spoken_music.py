"""配乐下分离的第三个声音应进入对白，伴奏仍为并行视图。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.decomposer.spoken_music import ORIGIN
from bvr.evaluation.separation import si_sdr


@pytest.mark.integration
def test_isolated_spoken_turn_under_instrumental_bed(tmp_path):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    source = Path(root) / "cases" / "BVR-037"
    engine = Decomposer(DecompositionConfig(auto_download=False, num_threads=2))
    project = engine.decompose(source / "mix.wav", tmp_path)
    speech = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert len(speech) == project.metadata["speakers_extracted"] == 3
    assert not any(t.kind == TrackKind.MUSIC_VOCALS for t in project.tracks)
    assert any(t.kind == TrackKind.MUSIC for t in project.tracks)
    (added,) = [t for t in speech if any(ORIGIN in note for note in t.notes)]
    assert {
        "audio-tagger",
        "silero-vad",
        "spleeter",
        "pyannote-segmentation-3.0",
        "eres2net_base",
        "wespeaker_en_r34_lm",
    } <= set(added.models)
    assert (
        si_sdr(sf.read(tmp_path / added.file)[0], sf.read(source / "ref-3.wav")[0]) > 10
    )
    mix = sf.read(tmp_path / "master.wav")[0]
    total = sum(
        sf.read(tmp_path / t.file)[0]
        for t in project.tracks
        if t.kind in (TrackKind.BACKGROUND, TrackKind.SPEECH)
    )
    np.testing.assert_allclose(total, mix, atol=1e-6)
