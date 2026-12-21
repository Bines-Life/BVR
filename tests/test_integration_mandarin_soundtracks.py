"""Score the actual WAVs, without supplying a speaker count, speaker ID or reference."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_mandarin_equal_level_dialogue_and_singing(tmp_path, monkeypatch):
    root = os.environ.get("BVR_MANDARIN_SOUNDTRACK_SOURCES")
    models = os.environ.get("BVR_MODELS_DIR")
    if not root or not models:
        pytest.skip(
            "requires local AISHELL-1/MIR-1K sources and offline separation models"
        )
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_soundtracks import RATE, fixtures, score

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=3), models_dir=models
    )
    expected = {
        "dev-a-both0",
        "dev-b-both0",
        "dev-a-song0",
        "hold-c-both0",
        "hold-d-both0",
    }
    checked = set()
    for name, refs, start, ix in fixtures(Path(root)):
        if name not in expected:
            continue
        dest = tmp_path / name
        engine.decompose((refs.sum(0), RATE), dest)
        row = score(dest, refs, start, ix)
        checked.add(name)
        if name == "dev-a-song0":
            assert row["speech_tracks"] == 0
        elif name == "dev-a-both0":
            assert row["spoken_to_speech"] > 0.65 and row["sung_to_speech"] < 0.36
            assert row["sung_to_song"] > 0.4 and row["spoken_snr_db"] > 2.5
        elif name == "hold-c-both0":
            assert row["spoken_to_speech"] > 0.50 and row["sung_to_speech"] < 0.07
            assert (
                row["speech_tracks"] <= 2
            )  # The singer-only residual is not a new speaker.
            assert row["sung_to_song"] > 0.50 and row["spoken_snr_db"] > 3
        elif name == "hold-d-both0":
            assert row["spoken_to_speech"] > 0.60 and row["sung_to_song"] > 0.70
            assert row["spoken_snr_db"] > 4 and row["sung_snr_db"] > 4
        else:
            assert row["spoken_to_song"] < 0.22 and row["spoken_to_speech"] > 0.60
            assert row["sung_to_song"] > 0.70 and row["spoken_snr_db"] > 4
        stems = [
            sf.read(f, dtype="float32")[0]
            for f in (dest / "tracks").glob("*.wav")
            if f.name.startswith("speech.")
            or f.name in ("background.wav", "music.vocals.wav")
        ]
        mix = refs.sum(0)
        err = mix - sum(stems, start=np.zeros_like(mix))
        assert np.max(abs(err - err.mean())) < 2e-5
    assert checked == expected
