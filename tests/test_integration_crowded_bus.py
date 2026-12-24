"""只读取混音文件，直到未知人数的工程都导出完毕再做对比喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation import si_sdr
from bvr.separation.variable_count import MODEL_ID


@pytest.mark.integration
@pytest.mark.parametrize("case,count", [("a-4-full", 4), ("a-5-full", 5)])
def test_music_routed_readers_preserve_accompaniment(tmp_path, case, count):
    """验证音乐优先路线找出全部朗读者时，伴奏轨仍然原封不动。"""
    fixtures = os.environ.get("BVR_CROWD_COUNT_FIXTURES")
    if os.environ.get("BVR_RUN_VARIABLE_COUNT") != "1" or not fixtures:
        pytest.skip(
            "requires the variable count model, SR-CorrNet and the crowd count mixtures"
        )
    folder = Path(fixtures) / case
    paths = {}
    projects = {}
    # 同一段混音跑两次：关掉与打开 crowded speech refine，好逐字节比对伴奏喵。
    for enabled in (False, True):
        engine = Decomposer(
            DecompositionConfig(
                auto_download=False, refine_crowded_speech=enabled, num_threads=4
            ),
            models_dir=os.environ.get("BVR_MODELS_DIR"),
        )
        paths[enabled] = tmp_path / str(enabled)
        projects[enabled] = engine.decompose(folder / "mix.wav", paths[enabled])
    tl = projects[True]
    dest = paths[True]
    assert tl.metadata["separation_route"] == "music_first:verified_crowded_dialogue"
    tracks = [t for t in tl.tracks if t.kind is TrackKind.SPEECH]
    assert len(tracks) == count and all(
        MODEL_ID in t.models and t.render_mode.value == "separated_stem" for t in tracks
    )
    # 开关 refine 之后，音乐轨必须一个字节都没变。
    music = lambda p: (p / "tracks/music.wav").read_bytes()
    assert music(dest) == music(paths[False])
    read = lambda p: sf.read(p, dtype="float32")[0]
    waves = np.stack([read(dest / t.file) for t in tracks])
    refs = np.stack([read(f) for f in sorted(folder.glob("speech_*.wav"))])
    # 用匈牙利算法在 SI-SDR 矩阵上找最佳分轨-参考配对。
    matrix = np.array([[si_sdr(v, r) for v in waves] for r in refs])
    i, j = linear_sum_assignment(-matrix)
    assert min(matrix[i, j]) > 8
    # 再挑出所有参考同时在响的帧，单独检查这一段的重叠分离能力喵。
    power = (refs.reshape(count, -1, 320) ** 2).mean(-1)
    all_on = np.repeat(
        (
            power
            > np.maximum(
                10 ** (-55 / 10), power.max(1, keepdims=True) * 10 ** (-35 / 10)
            )
        ).all(0),
        320,
    )
    assert all_on.sum() > 16000
    assert (
        min(
            si_sdr(waves[k, all_on], refs[row, all_on])
            for row, k in zip(i, j, strict=True)
        )
        > 7
    )
    # 所有分轨加背景要能精确还原 master.wav，加到 1.5e-6 量级。
    np.testing.assert_allclose(
        waves.sum(0) + read(dest / "tracks/background.wav"),
        read(dest / "master.wav"),
        atol=1.5e-6,
        rtol=0,
    )
