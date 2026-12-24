"""按渲染出的说话人打分，别把模型给的 overlap 标签当成真值喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr

RATE = 16000


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene,floors",
    [("echo", [14, 12]), ("three", [13, 10, 8]), ("interjection", [24, 13])],
)
def test_retain_each_voice_when_target_extraction_prefers_one_talker(
    tmp_path, scene, floors
):
    """目标提取偏向某一个人时，其余声音也要保住；三个场景各自有一套 SI-SDR 下限。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires the public echo-holdout fixtures and real separation models"
        )
    refs = []
    # 默认三声部配方：文件名、电平、起始偏移；按 floors 的长度截取需要的路数。
    recipe = [
        ("3575-170457-0046.flac", 0.065, 0.0),
        ("4507-16021-0031.flac", 0.050, 0.38),
        ("5683-32879-0019.flac", 0.045, 0.72),
    ][: len(floors)]
    limit = 4
    # echo 场景叠两条回声 tap（延迟秒数、增益），其余场景不叠。
    taps = [(0.091, 0.39), (0.207, -0.20)] if scene == "echo" else []
    if scene == "interjection":
        # interjection 换成「一句朗读 + 一句低电平插话」，限长也放到 6 秒。
        recipe = [
            ("198-209-0000.ogg", 0.065, 0.0),
            ("1580-141083-0051.flac", 0.023, 1.31),
        ]
        taps = [(0.147, 0.47)]
        limit = 6
    for name, gain, offset in recipe:
        path = Path(root) / name
        if not path.is_file():
            pytest.skip(
                "fetch benchmarks/stereo_sources.py --echo-holdout --mono-holdout"
            )
        orig = load_audio(path).samples[: 10 * RATE]
        voice = np.pad(
            (orig * (gain / np.sqrt(np.mean(orig * orig))))[: limit * RATE],
            (round(offset * RATE), 0),
        )
        # 手工卷积回声：先把尾巴补零，再按 tap 偏移把衰减副本叠进去。
        if taps:
            wet = np.pad(voice, (0, round(max(t for t, _ in taps) * RATE)))
            for t, g in taps:
                k = round(t * RATE)
                wet[k : k + len(voice)] += g * voice
            voice = wet
        refs.append(voice)
    # 各路长度补齐到最长，再相加并压到 0.85 满刻度以内。
    refs = [np.pad(a, (0, max(map(len, refs)) - len(a))) for a in refs]
    mix = sum(refs)
    mix *= min(1, 0.85 / np.max(np.abs(mix)))
    project = Decomposer(
        DecompositionConfig(num_threads=4, auto_download=False),
        models_dir=os.environ["BVR_MODELS_DIR"],
    ).decompose((mix, RATE), tmp_path)
    tracks = [t for t in project.tracks if t.kind == TrackKind.SPEECH]
    assert project.metadata["speaker_count_estimated"] and len(tracks) == len(refs)
    # 至少有一条 speech 轨带上了 activity 校验的 note，证明走了这条路径。
    assert any("sepformer:activity_checked" in ",".join(t.notes) for t in tracks)
    signals = [load_audio(tmp_path / t.file).samples for t in tracks]
    *_, order = permutation_metrics(mix, signals, refs, compute_audio_metrics=False)
    for i, ref, floor in zip(order, refs, floors, strict=True):
        assert si_sdr(signals[i], ref) > floor
    residual = [
        load_audio(tmp_path / t.file).samples
        for t in project.tracks
        if t.kind in (TrackKind.BACKGROUND, TrackKind.MUSIC_VOCALS)
    ]
    # speech 加残差轨必须能还原 mix，相对误差小于 1%。
    assert np.linalg.norm(mix - sum(signals + residual)) < 0.01 * np.linalg.norm(mix)
