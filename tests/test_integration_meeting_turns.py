"""未知人数的会议导出：先产出混音干声，再拿各人麦克风参考去打分喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind


@pytest.mark.integration
@pytest.mark.parametrize(
    "name,preserve",
    [("EN2002b-three", None), ("ES2004b-three", "speech.speaker_02.wav")],
)
def test_three_actual_meeting_speakers(tmp_path, name, preserve, monkeypatch):
    """真实三人会议里要恰好分出三条 speech 轨，且麦克风参考打分达标。"""
    if os.environ.get("BVR_RUN_AMI") != "1":
        pytest.skip("requires AMI mixture and four individual microphone shards")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from ami_meeting_trials import GROUPS, excerpts
    from ami_microphone_refs import read_microphones
    from score_ami_microphones import microphone_scores

    # 有 preserve 的那组用 additional 片段，否则用 original 组。
    group = "additional" if preserve else "original"
    entries = excerpts(Path(os.environ["BVR_AMI_MIX_SHARD"]), group=group)
    _, x, _, who = next(r for r in entries if r[0] == name)
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=3),
        models_dir=os.environ["BVR_MODELS_DIR"],
    )
    dest = tmp_path / name
    project = engine.decompose((x, 16000), dest)
    tracks = [t for t in project.tracks if t.kind is TrackKind.SPEECH]
    assert len(tracks) == 3
    # 三人场景应该走 verified overlap turns 这条分离路线。
    assert project.metadata["separation_route"] == "mono:verified_overlap_turns"
    # 小工具：把 WAV 读成 float32 波形。
    read = lambda f: sf.read(f, dtype="float32")[0]
    waves = [read(dest / t.file) for t in tracks]
    assert all(t.clips for t in tracks)
    # 三条 speech 轨加上 background 必须能还原 master.wav，误差压到 1.5e-6。
    np.testing.assert_allclose(
        np.sum(waves, axis=0) + read(dest / "tracks/background.wav"),
        read(dest / "master.wav"),
        rtol=0,
        atol=1.5e-6,
    )
    if preserve:
        # 把同一份媒体喂给普通的双说话人导出流程；修复步骤绝不能改动已经分离好的 guide 波形。
        from bvr.decomposer import service

        monkeypatch.setattr(service, "split_mixed_turn", lambda *_: None)
        original = tmp_path / "original"
        base = engine.decompose((x, 16000), original)
        assert base.metadata["speakers_extracted"] == 2
        assert (dest / "tracks" / preserve).read_bytes() == (
            original / "tracks" / preserve
        ).read_bytes()
    meeting = name.split("-")[0]
    start = GROUPS[group][meeting][3]
    # 读出四个耳麦麦克风作为打分参考，只取当前这段音频对应的窗口。
    mics = read_microphones(
        sorted(
            Path(os.environ["BVR_AMI_HEADSETS"]).glob(
                os.environ.get("BVR_AMI_HEADSET_GLOB", "asr-?.parquet")
            )
        ),
        {name: (meeting, start, len(x))},
    )[name]
    scores = microphone_scores(x, waves, who, mics)
    assert scores["usable"]
    # 每个人都要拿到有效结果：整体 SI-SDR 大于 4.5 dB，重叠段大于 4 dB。
    for s in scores["people"].values():
        assert s is not None and s["si_sdr"] > 4.5 and s["overlap_si_sdr"] > 4
