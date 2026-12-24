"""直接给落盘的 WAV 打分：不给说话人数、说话人 ID，也不喂参考喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_mandarin_equal_level_dialogue_and_singing(tmp_path, monkeypatch):
    """等电平的普通话朗读与演唱混合，逐场景检查干声归属、串音上限和重构守恒。"""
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
    # 五个指定场景，dev 是开发集、hold 是留出集，跑完必须一个不落。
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
        # 纯演唱对照：一条 speech 轨都不该出现，别自作聪明。
        if name == "dev-a-song0":
            assert row["speech_tracks"] == 0
        # dev-a 两路都在：朗读归 speech、演唱归 song，串音各自压在阈值下。
        elif name == "dev-a-both0":
            assert row["spoken_to_speech"] > 0.65 and row["sung_to_speech"] < 0.36
            assert row["sung_to_song"] > 0.4 and row["spoken_snr_db"] > 2.5
        # hold-c 最难：只准两轨，纯歌手的残差不算新说话人。
        elif name == "hold-c-both0":
            assert row["spoken_to_speech"] > 0.50 and row["sung_to_speech"] < 0.07
            assert (
                row["speech_tracks"] <= 2
            )  # 只有歌手的残差不算新说话人。
            assert row["sung_to_song"] > 0.50 and row["spoken_snr_db"] > 3
        elif name == "hold-d-both0":
            assert row["spoken_to_speech"] > 0.60 and row["sung_to_song"] > 0.70
            assert row["spoken_snr_db"] > 4 and row["sung_snr_db"] > 4
        # dev-b：朗读不许漏进 song 轨，演唱也不许漏进 speech 轨。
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
