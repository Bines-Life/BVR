"""把渲染结果与参考对比，全程不告诉模型人数喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

# 全部素材统一按 16 kHz 处理。
RATE = 16000


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene,floors",
    [("one-reflected", [25]), ("two-reflected", [9, 8]), ("three-short", [14, 10, 14])],
)
def test_short_and_reflected_people_are_separate_waveforms(tmp_path, scene, floors):
    """验证短句和带反射的说话人都能被拆成独立的干净波形。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires public speech fixtures and both real separation models")

    def voice(name, level):
        """读入一条参考语音并截到 10 秒，按指定 RMS 电平缩放。"""
        f = Path(root) / name
        if not f.is_file():
            pytest.skip("fetch benchmarks/stereo_sources.py --mono-holdout")
        x = load_audio(f).samples[: 10 * RATE]
        return x * (level / np.sqrt(np.mean(x * x)))

    if scene == "three-short":
        # 三条短句分别从 0 / 0.6 / 1.2 秒开始，前面补零做时间错位。
        refs = [
            np.pad(voice(k, g), (round(t * RATE), 0))
            for k, g, t in [
                ("260-123440-0006.flac", 0.065, 0.0),
                ("1580-141083-0051.flac", 0.048, 0.6),
                ("4446-2273-0017.flac", 0.055, 1.2),
            ]
        ]
    else:
        dry = (
            [voice("4446-2273-0017.flac", 0.055)]
            if scene == "one-reflected"
            else [
                voice("6930-75918-0000.flac", 0.065),
                np.pad(voice("4446-2275-0005.flac", 0.050), (round(0.45 * RATE), 0)),
            ]
        )
        refs = []
        for x in dry:
            # 尾部多留 0.23 秒，好让后面几路反射回声落得下。
            z = np.pad(x, (0, round(0.23 * RATE)))
            # 三个延迟 0.04 / 0.11 / 0.23 秒的反射，其中第二个是反相的喵。
            for t, g in ((0.04, 0.32), (0.11, -0.16), (0.23, 0.21)):
                i = round(t * RATE)
                z[i : i + len(x)] += g * x
            refs.append(z)
    # 统一补零到最长长度，直接相加得到混音，再压到峰值 0.85 以内。
    refs = [np.pad(x, (0, max(map(len, refs)) - len(x))) for x in refs]
    mix = sum(refs)
    mix *= min(1.0, 0.85 / np.abs(mix).max())
    p = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((mix, RATE), tmp_path)

    def read(kind):
        """按轨道类型把输出 wav 读回成列表，后续要按类型比对。"""
        return [
            load_audio(tmp_path / t.file).samples for t in p.tracks if t.kind == kind
        ]

    speech = read(TrackKind.SPEECH)
    assert p.metadata["speaker_count_estimated"] and len(speech) == len(refs)
    *_, order = permutation_metrics(mix, speech, refs, compute_audio_metrics=False)
    assert all(
        si_sdr(speech[i], ref) > floor
        for i, ref, floor in zip(order, refs, floors, strict=True)
    )
    # 所有轨道加起来必须能还原混音，残差不到 1% 喵。
    assert (
        np.linalg.norm(
            mix
            - sum(speech + read(TrackKind.BACKGROUND) + read(TrackKind.MUSIC_VOCALS))
        )
        / np.linalg.norm(mix)
        < 0.01
    )
