"""公开混音上的盲导出：参考素材要等分解跑完才去读喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    "key,case",
    [
        ("BVR_FIFTH_EXTRA_FIXTURES", "68-four"),
        ("BVR_FIFTH_EXTRA_FIXTURES", "68-fifth"),
        ("BVR_CROWD_COUNT_FIXTURES", "b-single-echo"),
    ],
)
def test_unknown_count_subset_dialogue(tmp_path, key, case):
    """未知人数的子集对白：每路都要匹配上，全员同时发声的片段还要再单独打分。"""
    root = os.environ.get(key)
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(f"requires {key} and the cached separation models")
    folder = Path(root) / case
    mix, rate = sf.read(folder / "mix.wav", dtype="float32")
    # 打开 refine_crowded_speech，专门考验拥挤语音的精修分支。
    engine = Decomposer(
        DecompositionConfig(
            auto_download=False, num_threads=4, refine_crowded_speech=True
        ),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    metadata = engine.decompose((mix, rate), tmp_path)
    tracks = [t for t in metadata.tracks if t.kind is TrackKind.SPEECH]
    # 带回声的那个样例只该留下一条轨，而且不该走 verified_subsets 路线。
    if case.endswith("echo"):
        assert (
            len(tracks) == 1
            and metadata.metadata["separation_route"] != "mono:verified_subsets"
        )
        return
    refs = [sf.read(f, dtype="float32")[0] for f in sorted(folder.glob("speech_*.wav"))]
    outputs = [sf.read(tmp_path / t.file, dtype="float32")[0] for t in tracks]
    count = 4 if case == "68-four" else 5
    assert len(outputs) == len(refs) == count
    # 用匈牙利算法找最优一一对应，整体下限 8 dB。
    matrix = np.array([[si_sdr(y, ref) for y in outputs] for ref in refs])
    i, j = linear_sum_assignment(-matrix)
    assert min(matrix[i, j]) > 8
    # 再挑出所有声音同时可听的片段，用同一套对应关系重新打分。
    width = round(0.02 * rate)
    # 按 20 ms 分帧算均方能量；不足一帧的尾巴补零到整帧。
    activity = np.mean(
        np.pad(refs, ((0, 0), (0, -len(mix) % width))).reshape(count, -1, width) ** 2,
        axis=-1,
    )
    # 同时满足两个条件才算有声：绝对门限 -55 dB，或比本路峰值低 35 dB 以内。
    active = activity > np.maximum(
        10 ** (-55 / 10), activity.max(axis=1, keepdims=True) * 10 ** (-35 / 10)
    )
    together = np.repeat(active.all(0), width)[: len(mix)]
    # 重叠段总长要超过半秒，样本太短就没统计意义了。
    assert together.sum() > 0.5 * rate
    assert (
        min(
            si_sdr(outputs[k][together], refs[idx][together])
            for idx, k in zip(i, j, strict=True)
        )
        > 5
    )
