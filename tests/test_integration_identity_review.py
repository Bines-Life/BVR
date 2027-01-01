"""Exercise the deployed waveform reviewer on real utterances with known owners.

BVR_TURNS must be the prepared benchmark output, BVR_REVIEW_MODELS the offline weights.
No names or labels are supplied to the reviewer. This is a controlled *last-stage* test.
"""

import json
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr.config import EngineConfig
from bvr.decomposer.identity_review import review_tracks
from bvr.decomposer.types import _RenderedTrack
from bvr.embedding import CamPlusEmbedder
from bvr.models import ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL
from bvr.timeline import RenderMode, TimelineClip, TrackKind


@pytest.mark.integration
def test_labeled_alternating_speakers_with_real_waveforms():
    roots = [os.getenv(k) for k in ("BVR_TURNS", "BVR_REVIEW_MODELS")]
    if not all(roots):
        pytest.skip("requires prepared BVR-Turns corpus and voiceprint models")
    root, models = map(Path, roots)
    groups = defaultdict(dict)
    for case in json.loads((root / "manifest.json").read_text())["cases"]:
        audio, sr = sf.read(root / "cases" / case["id"] / "mix.wav", dtype="float32")
        assert sr == 16000
        for turn in case["turns"]:
            groups[case["language"], turn["speaker"]][turn["utterance"]] = audio[
                turn["start"] : turn["end"]
            ]
    nets = [
        CamPlusEmbedder(models / m.filename, EngineConfig(num_threads=2)).embed
        for m in (ERES2NET_BASE_MODEL, WESPEAKER_EN_R34_LM_MODEL)
    ]
    exact = 0
    num = 0
    for (la, sa), (lb, sb) in combinations(
        sorted(k for k, x in groups.items() if len(x) >= 4), 2
    ):
        if la != lb:
            continue
        times = []
        parts = []
        clock = 0
        for seq in zip(
            *[sorted(groups[key].items())[:4] for key in [(la, sa), (lb, sb)]],
            strict=True,
        ):
            for _, segment in seq:
                n = len(segment) // 16 * 16
                parts.extend([segment[:n], np.zeros(4800, "float32")])
                times.append(TimelineClip(clock // 16, (clock + n) // 16))
                clock += n + 4800
        x = np.concatenate(parts)
        t = _RenderedTrack(
            "x", TrackKind.SPEECH, "anon", x, RenderMode.SEPARATED_STEM, tuple(times)
        )
        out, decisions = review_tracks([t], 16000, nets, 2)
        num += 1
        if decisions:
            assert len(out) == 2 and decisions[0]["action"] == "split"
            assert out[0].clips == tuple(times[::2]) and out[1].clips == tuple(
                times[1::2]
            )
            np.testing.assert_array_equal(x, out[0].audio + out[1].audio)
            exact += 1
    assert num and exact >= num / 2
    print(f"exact splits {exact}/{num}; wrong assignments 0")
