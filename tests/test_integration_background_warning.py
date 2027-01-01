"""未交付的对白留在导出的背景中时，只补提示，不动音频和字幕。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import BVRPipeline, DecompositionConfig


@pytest.mark.integration
def test_pruned_speaker_warns_on_export_without_changing_tracks(tmp_path, monkeypatch):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    path = Path(root) / "cases" / "BVR-020" / "mix.wav"
    audio, rate = sf.read(path, dtype="float32")
    source = audio / 4, rate
    pipeline = BVRPipeline(
        DecompositionConfig(auto_download=False, num_threads=2, num_speakers=2),
        use_itn=False,
    )
    out = tmp_path / "reviewed"
    result = pipeline.process(source, out)
    warning = "possible_unresolved_speech_in_background"
    assert result["warnings"].count(warning) == 1
    assert result["metadata"]["separation_route"] == "conventional"
    for name in ("timeline.json", "timeline.asr.json"):
        assert json.loads((out / name).read_text())["warnings"] == result["warnings"]

    # 同一实例关闭提示复核，对比最终交付的内容，包括实际 WAV 和每个 token。
    monkeypatch.setattr(pipeline._decomposer, "_export_has_speech", lambda *a: False)
    old = tmp_path / "without_review"
    previous = pipeline.process(source, old)
    assert warning not in previous["warnings"]
    assert previous["tracks"] == result["tracks"]
    for track in result["tracks"]:
        name = track["file"]
        np.testing.assert_array_equal(sf.read(out / name)[0], sf.read(old / name)[0])


@pytest.mark.integration
def test_dialogue_under_music_warns_even_with_three_exported_speakers(
    tmp_path, monkeypatch
):
    root = os.getenv("BVR_DIALOGUE_46")
    if not root:
        pytest.skip("set BVR_DIALOGUE_46 to a prepared BVR-Dialogue-46 corpus")
    source = Path(root) / "cases" / "BVR-037" / "mix.wav"
    pipeline = BVRPipeline(
        DecompositionConfig(auto_download=False, num_threads=2), use_itn=False
    )
    out = tmp_path / "reviewed"
    result = pipeline.process(source, out)
    assert result["metadata"]["separation_route"] == "music_first:turn_grouping"
    assert sum(t["kind"] == "speech" for t in result["tracks"]) == 3
    assert result["warnings"].count("possible_unresolved_speech_in_background") == 1
    for name in ("timeline.json", "timeline.asr.json"):
        assert json.loads((out / name).read_text())["warnings"] == result["warnings"]

    monkeypatch.setattr(
        "bvr.decomposer.background_rendering.missed_dialogue", lambda *a: False
    )
    old = tmp_path / "without_review"
    previous = pipeline.process(source, old)
    assert "possible_unresolved_speech_in_background" not in previous["warnings"]
    assert previous["tracks"] == result["tracks"]
    for track in result["tracks"]:
        name = track["file"]
        np.testing.assert_array_equal(sf.read(out / name)[0], sf.read(old / name)[0])
