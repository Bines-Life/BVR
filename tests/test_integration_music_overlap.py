"""人声叠在音乐上时，要查波形质量，别只数轨数就算过关喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr


@pytest.mark.integration
@pytest.mark.parametrize("mono,minimum_sdr", [(True, 10.0), (False, 18.0)])
def test_two_voices_over_music_without_count_hint(tmp_path, mono, minimum_sdr):
    """不给人数提示，两路对白叠音乐：单声道与立体声各自的 SI-SDR 门槛不同。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires the public sources from benchmarks/stereo_sources.py and SepFormer"
        )
    rate = 16000

    def clip(name, start, level):
        """截 5 秒素材并按 RMS 调到指定电平。"""
        x = load_audio(Path(root) / name).samples[start * rate : (start + 10) * rate]
        return x[: 5 * rate] * (level / np.sqrt(np.mean(x * x)))

    # 两路对白加一段华尔兹：立体声左右声道给 a、b 不同配比，音乐两声道相同。
    a = clip("198-209-0000.ogg", 0, 0.065)
    b = clip("3436-172162-0000.ogg", 0, 0.05)
    m = clip("147793__setuniman__sweet-waltz-0i-22mi.ogg", 5, 0.032)
    mix = np.column_stack((1.7 * a + 0.5 * b + m, 0.3 * a + 1.5 * b + m))
    gain = min(1.0, 0.85 / abs(mix).max())
    # 单声道分支取左右平均；注意用 float64 累加再转回 float32，避免求和精度损失。
    mid = gain * mix.mean(axis=1, dtype=np.float64).astype("float32")
    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mid if mono else gain * mix, rate), tmp_path)

    def stems(kind):
        """读出指定 `TrackKind` 的全部轨道波形。"""
        return [
            load_audio(tmp_path / t.file).samples
            for t in project.tracks
            if t.kind is kind
        ]

    speech = stems(TrackKind.SPEECH)
    assert project.metadata["speaker_count_estimated"] and len(speech) == 2
    assert project.metadata["separation_route"] == "music_first:verified_overlap"
    # 立体声能测出空间重叠区间，单声道测不出来，这个布尔值正好相反。
    assert bool(project.metadata["music_first_spatial_overlap_intervals"]) != mono
    _, _, _, _, _, order = permutation_metrics(
        mid, speech, [a, b], compute_audio_metrics=False
    )
    assert (
        min(si_sdr(speech[i], ref) for i, ref in zip(order, (a, b), strict=True))
        > minimum_sdr
    )
    (bg,) = stems(TrackKind.BACKGROUND)
    (music,) = stems(TrackKind.MUSIC)
    # 音乐可能落在 background 也可能落在 music，两者取较好的那个；立体声门槛更高。
    assert min(si_sdr(bg, m), si_sdr(music, m)) > (4 if mono else 7)
    # 重构守恒：两路 speech 加 background 要还原 mid，相对误差小于 0.5%。
    assert np.linalg.norm(sum(speech) + bg - mid) / np.linalg.norm(mid) < 0.005
