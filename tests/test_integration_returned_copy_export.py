"""Validate the exported waveforms of the Mandarin feedback clip, not just its metadata."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.integration
def test_only_the_verified_residual_moves_between_the_two_real_stems():
    root = os.environ.get("BVR_RETURNED_COPY_COMPARISON")
    if not root:
        pytest.skip(
            "requires same-configuration baseline and candidate projects for BV1MHUsY1EQu"
        )
    old, new = (Path(root) / folder / "BV1MHUsY1EQu" for folder in ("第四轮", "第五轮"))
    tl = json.loads((new / "timeline.json").read_text())
    rate = tl["sample_rate"]
    [(start, end)] = tl["metadata"]["soundtrack_residual_copies"]
    assert 153.1 < start < end < 154.6
    names = {p.relative_to(old) for p in old.rglob("*.wav")}
    assert names == {p.relative_to(new) for p in new.rglob("*.wav")}
    changed = {
        n.as_posix() for n in names if (old / n).read_bytes() != (new / n).read_bytes()
    }
    assert changed == {"tracks/speech.speaker_01.wav", "tracks/music.vocals.wav"}

    def read(d, n):
        return sf.read(d / "tracks" / (n + ".wav"), dtype="float64")[0]

    s = slice(round(start * rate), round(end * rate))
    prior = read(old, "speech.speaker_01")
    move = read(new, "speech.speaker_01") - prior
    song = read(old, "music.vocals")
    left = read(new, "music.vocals")
    np.testing.assert_allclose(move, song - left, rtol=0, atol=2e-5)
    assert np.linalg.norm(left[s]) < 0.82 * np.linalg.norm(song[s])
    # Rendering at 44.1 kHz extends the edge of the 16 kHz edit by a few samples.
    assert not np.any(move[: s.start - rate // 100]) and not np.any(
        move[s.stop + rate // 100 :]
    )
