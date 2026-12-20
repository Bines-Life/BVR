"""Compare the second round directly with the first user-reviewable waveform exports."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
@pytest.mark.parametrize(
    "video,start,end,owner,other",
    [
        ("BV14bC1zAEES", 4.16, 5.17, "speaker_01", "background"),
        ("BV14bC1zAEES", 5.70, 6.27, "speaker_03", "background"),
        ("BV1MHUsY1EQu", 147.5, 154.975, "speaker_01", "music.vocals"),
    ],
)
def test_words_change_owner_in_the_exported_waves(video, start, end, owner, other):
    before = os.environ.get("BVR_FEEDBACK_PREVIOUS")
    after = os.environ.get("BVR_FEEDBACK_EXPORTS")
    if not before or not after:
        pytest.skip("requires both rounds of actual exported video projects")
    old, new = Path(before) / video, Path(after) / video
    r = json.loads((new / "timeline.json").read_text())["sample_rate"]

    def track(proj, name):
        return sf.read(
            proj / "tracks" / (name + ".wav"),
            start=round(start * r),
            stop=round(end * r),
            dtype="float32",
        )[0]

    orig = track(old, "speech." + owner)
    now = track(new, "speech." + owner)
    removed = track(old, other) - track(new, other)
    gain = now - orig
    assert np.linalg.norm(gain) > 0.10 * np.linalg.norm(track(old, other))
    np.testing.assert_allclose(gain, removed, rtol=0, atol=2e-5)
    assert np.linalg.norm(track(new, other)) < 0.95 * np.linalg.norm(track(old, other))
    assert sorted(f.name for f in (old / "tracks").glob("speech.*.wav")) == sorted(
        f.name for f in (new / "tracks").glob("speech.*.wav")
    )
