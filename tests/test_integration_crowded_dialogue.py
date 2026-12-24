"""把导出的 WAV 对到独立朗读者上；人数和参考都不会喂给 BVR 喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation import si_sdr
from bvr.separation.wideband import WidebandSeparator


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene,without_pair",
    [
        ("61-four", False),
        ("61-fifth", False),
        ("61-own-sibilants", False),
        ("61-high-fifth", False),
        ("61-four", True),
    ],
)
def test_unknown_count_crowded_dialogue(tmp_path, scene, without_pair):
    """验证拥挤对话在未知人数下的分离，以及没有双人模型或证据含糊时的回退行为。"""
    # 齿音类场景要读另一组环境变量里的素材目录喵。
    key = (
        "BVR_FIFTH_BAND_FIXTURES"
        if scene in {"61-own-sibilants", "61-high-fifth"}
        else "BVR_FIFTH_FIXTURES"
    )
    root = os.environ.get(key)
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(f"requires {key} from fifth_speaker_trials.py and cached models")
    q = Path(root) / scene
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    if without_pair:
        # 模拟升级前的离线缓存：现有资源齐全，但缺双人模型，走空目录就找不到。
        engine._pair_separator = WidebandSeparator(
            tmp_path / "empty", download=False, sources=2
        )
    x, rate = sf.read(q / "mix.wav", dtype="float32")
    project = tmp_path / "project"
    timeline = engine.decompose((x, rate), project)
    tracks = [t for t in timeline.tracks if t.kind is TrackKind.SPEECH]
    route = timeline.metadata["separation_route"]
    if without_pair:
        # 缺双人模型时应退回常规路线，人数只按 5 人估出来。
        assert route == "conventional" and len(tracks) == 5
        return
    if scene in {"61-own-sibilants", "61-high-fifth"} and route == "conventional":
        # 上频带证据含糊时选择弃权，就必须真的保住每一条旧分轨，
        # 连基线分错的那几条也不能动喵。
        engine._pair_separator = WidebandSeparator(
            tmp_path / "empty", download=False, sources=2
        )
        fallback = tmp_path / "without-pair"
        engine.decompose((x, rate), fallback)

        def stems(d):
            """把 tracks 目录下所有 wav 按文件名读成字节字典，方便整目录比对。"""
            return {f.name: f.read_bytes() for f in (d / "tracks").glob("*.wav")}

        assert stems(project) == stems(fallback)
        return
    refs = [sf.read(p, dtype="float32")[0] for p in sorted(q.glob("speech_*.wav"))]
    assert len(tracks) == len(refs) and route == "mono:verified_pair_auditions"
    waves = [sf.read(project / t.file, dtype="float32")[0] for t in tracks]
    # 用 SI-SDR 矩阵加匈牙利匹配，确认每条轨都只对得上唯一一个人。
    scores = np.array([[si_sdr(e, r) for e in waves] for r in refs])
    rows, cols = linear_sum_assignment(-scores)
    # 每个朗读者都要能独立使用，多出来的第五个人也不例外喵。
    assert min(scores[rows, cols]) > (6 if len(refs) == 5 else 9)
