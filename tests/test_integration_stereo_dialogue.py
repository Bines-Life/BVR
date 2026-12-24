"""可选回归：拿两段不同的干净 LibriSpeech 语音来试立体声场景喵。"""

import os
from pathlib import Path

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.audio import load_audio
from bvr.evaluation.separation import permutation_metrics, si_sdr
from bvr.timeline import RenderMode


@pytest.mark.integration
def test_recovers_missing_voice_with_spatial_evidence_but_without_a_count_hint(
    tmp_path,
):
    """不给人数提示，只靠空间证据把漏掉的那一路找回来，并验证渲染模式与重构守恒。"""
    root = os.environ.get("BVR_STEREO_TEST_SOURCES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip("requires the public fixtures from benchmarks/stereo_sources.py")
    rate = 16000
    a, b = [
        load_audio(Path(root) / name).samples
        for name in ("6930-75918-0000.flac", "4446-2275-0005.flac")
    ]
    a = a * (0.065 / np.sqrt(np.mean(a * a)))
    b = b * (0.05 / np.sqrt(np.mean(b * b)))
    # b 晚 0.45 秒进场，两路补零到同一长度。
    offset = round(0.45 * rate)
    length = max(len(a), offset + len(b))
    a = np.pad(a, (0, length - len(a)))
    b = np.pad(b, (offset, length - offset - len(b)))
    # 立体声两个声道给 a、b 相反的配比，制造明确的空间位置差异。
    stereo = np.column_stack((0.2 * a + 1.3 * b, 1.8 * a + 0.7 * b))
    gain = min(1, 0.85 / abs(stereo).max())
    stereo *= gain
    # 参考也乘同一个 gain，这样后面的 SI-SDR 和重构对比才在同一个尺度上。
    a *= gain
    b *= gain
    project = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=4),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    ).decompose((stereo, rate), tmp_path)
    tracks = [t for t in project.tracks if t.kind is TrackKind.SPEECH]
    assert project.metadata["speaker_count_estimated"] and len(tracks) == 2
    assert project.metadata["separation_route"] == "stereo:verified_positions"
    assert all(t.render_mode is RenderMode.SEPARATED_STEM for t in tracks)
    signals = [load_audio(tmp_path / t.file).samples for t in tracks]
    _, _, _, _, _, order = permutation_metrics(
        a + b, signals, [a, b], compute_audio_metrics=False
    )
    # 干净素材，两路都要超过 20 dB 才算合格。
    assert (
        min(si_sdr(signals[i], ref) for i, ref in zip(order, (a, b), strict=True)) > 20
    )
    reconstructed = sum(signals)
    for t in project.tracks:
        if t.kind is TrackKind.BACKGROUND:
            reconstructed += load_audio(tmp_path / t.file).samples
    # speech 加 background 要能还原 a + b，相对误差小于 1%。
    assert np.linalg.norm(reconstructed - (a + b)) / np.linalg.norm(a + b) < 0.01
