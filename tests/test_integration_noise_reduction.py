"""在 BVR-Dialogue-46 原始混音上检查人声总线与背景剔除，不依赖分轨结果。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig
from bvr.decomposer.audio_ops import _normalized_with_gain
from bvr.decomposer.noise_reduction import reduce_background
from bvr.evaluation.separation import si_sdr


@pytest.mark.integration
def test_noise_reduction_preserves_the_other_speakers():
    if not os.getenv("BVR_DIALOGUE_46"):
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    root = Path(os.environ["BVR_DIALOGUE_46"])
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False,
            single="speech",
            enable_blind_speaker_separation=False,
            enable_target_extraction=False,
            enable_diarization=False,
        )
    )
    gains, scores = [], []
    controls = 0
    for case in json.loads((root / "manifest.json").read_text())["cases"]:
        folder = root / "cases" / case["id"]
        mix, rate = sf.read(folder / "mix.wav", dtype="float32")
        assert rate == 16000
        scaled, gain = _normalized_with_gain(mix)
        y = reduce_background(engine, scaled)
        if case["background"] != "noise":
            # 干净发言、回声和合成伴奏均应保持原路由。
            assert y is None, case["id"]
            controls += 1
            continue

        assert y is not None and y.shape == mix.shape, case["id"]
        speech = y / gain
        refs = [sf.read(folder / s["reference"])[0] for s in case["speakers"]]
        noise = sf.read(folder / "background.wav")[0]
        # 逐人拟合增益，避免只留下主讲人、整体 SI-SDR 仍然升高。
        projection = np.linalg.lstsq(
            np.stack([*refs, noise], axis=1), speech, rcond=None
        )[0]
        assert min(projection[:-1]) > 0.60, (case["id"], projection)
        assert abs(projection[-1]) < 0.55, (case["id"], projection)
        gains.append(projection[-1])
        target = sum(refs)
        before = si_sdr(mix, target)
        after = si_sdr(speech, target)
        assert after > before + 1.5, (case["id"], before, after)
        scores.append((before, after, si_sdr(mix - speech, noise)))

    assert (len(scores), controls) == (11, 35)
    print(
        "mean speech SI-SDR before/after and background SI-SDR (dB)",
        np.mean(scores, axis=0),
    )
    print("mean background gain on speech", np.mean(gains))
