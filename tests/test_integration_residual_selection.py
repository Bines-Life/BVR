"""从本地 BVR-Turns 单人话轮构成不等长的双人连续重叠，不依赖声纹库。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind, si_sdr


@pytest.mark.integration
def test_two_speaker_limit_keeps_the_shorter_independent_voice(tmp_path):
    root = os.getenv("BVR_TURNS")
    if not root:
        pytest.skip("set BVR_TURNS to a prepared BVR-Turns corpus")
    pytest.importorskip("speechbrain")
    source = Path(root)
    cases = {
        c["id"]: c for c in json.loads((source / "manifest.json").read_text())["cases"]
    }

    def take(group, utterance):
        case = cases[f"TURN-ZH-{group}-ORDINARY"]
        turn = next(t for t in case["turns"] if t["utterance"] == utterance)
        file = next(
            s["reference"] for s in case["speakers"] if s["role"] == turn["role"]
        )
        y, rate = sf.read(source / "cases" / case["id"] / file, dtype="float32")
        assert rate == 16000
        return y[turn["start"] : turn["end"]]

    gap = np.zeros(4000, np.float32)
    left = np.concatenate(
        (
            take(2, "BAC009S0908W0233"),
            gap,
            take(5, "BAC009S0908W0466"),
            gap,
            take("TRIO", "BAC009S0908W0228"),
        )
    )
    right = np.concatenate(
        (
            take(2, "BAC009S0764W0243"),
            gap,
            take(3, "BAC009S0764W0409"),
            gap,
            take("TRIO", "BAC009S0764W0156"),
        )
    )
    n = max(len(left), len(right))
    refs = [np.pad(y, (0, n - len(y))) for y in (left, right)]
    path = tmp_path / "overlap.wav"
    sf.write(path, np.clip(sum(refs), -1, 1), 16000, subtype="PCM_16")
    out = tmp_path / "project"
    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2, max_speakers=2)
    ).decompose(path, out)
    speech = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert len(speech) == 2
    waves = [sf.read(out / t.file)[0] for t in speech]
    scores = np.array([[si_sdr(y, ref) for y in waves] for ref in refs])
    assert scores[linear_sum_assignment(scores, maximize=True)].min() > 1, scores
    background = sf.read(out / "tracks" / "background.wav")[0]
    np.testing.assert_allclose(sum(waves) + background, sf.read(path)[0], atol=1e-6)
