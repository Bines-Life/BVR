"""Review the real weak phrase without assuming the reference mix is a clean speaker."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
def test_faint_voice_changes_only_the_existing_clips_and_their_background():
    before, after = (
        os.environ.get(k) for k in ("BVR_FAINT_BASE", "BVR_FEEDBACK_EXPORTS")
    )
    if not before or not after:
        pytest.skip("requires two user video projects from consecutive runs")
    base, new = [Path(folder) / "BV14bC1zAEES" for folder in (before, after)]

    def hashes(folder):
        return {
            f.name: hashlib.sha256(f.read_bytes()).digest()
            for f in [folder / "master.wav", *(folder / "tracks").glob("*.wav")]
        }

    old, now = hashes(base), hashes(new)
    assert old.keys() == now.keys()
    assert {k for k in old if old[k] != now[k]} == {
        "speech.speaker_07.wav",
        "background.wav",
    }
    read = lambda folder, stem: sf.read(
        folder / "tracks" / (stem + ".wav"), dtype="float32"
    )[0]
    tl = json.loads((new / "timeline.json").read_text())
    r = tl["sample_rate"]
    speaker = read(new, "speech.speaker_07") - read(base, "speech.speaker_07")
    background = read(base, "background") - read(new, "background")
    np.testing.assert_allclose(background, speaker, rtol=0, atol=2e-5)
    np.testing.assert_allclose(
        tl["metadata"]["soundtrack_faint_turns"],
        [(55.35, 55.75), (56.05, 56.55)],
        rtol=0,
        atol=0.001,
    )
    unchanged = np.ones(len(speaker), dtype=bool)
    for start, stop in tl["metadata"]["soundtrack_faint_turns"]:
        sl = slice(round(start * r), round(stop * r))
        assert np.sqrt(np.mean(speaker[sl] ** 2)) > 0.01
        # Allow the output resampler's impulse response either side of a clip.
        unchanged[round((start - 0.005) * r) : round((stop + 0.005) * r)] = False
    assert np.max(abs(speaker[unchanged])) < 1.0e-5
