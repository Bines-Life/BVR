"""四人对话的端到端回归；参考素材全程都不会进入分解流程喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.optimize import linear_sum_assignment

from bvr import Decomposer, DecompositionConfig, RenderMode, TrackKind
from bvr.evaluation.separation import si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    "scene", ["four-short", "four-full", "four-quiet", "three-fragmented"]
)
def test_unknown_count_four_dialogue(tmp_path, scene):
    """验证未知人数的四人对话能正确选定路线并还原每路说话。"""
    root = os.environ.get("BVR_REMIX_TRIPLET_FIXTURES")
    if os.environ.get("BVR_RUN_INTEGRATION") != "1" or not root:
        pytest.skip(
            "requires fragment_remixes.py --triplets and installed separation models"
        )
    q = Path(root) / scene
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    mix, rate = sf.read(q / "mix.wav", dtype="float32")
    tl = engine.decompose((mix, rate), tmp_path / "project")
    tracks = [
        tmp_path / "project" / t.file for t in tl.tracks if t.kind is TrackKind.SPEECH
    ]
    route = tl.metadata["separation_route"]
    if scene == "four-quiet":
        # 太弱的候选互相矛盾，只能认定有一个声音对不上，不该走四人路线喵。
        assert (
            route != "mono:verified_four_speakers"
        )  # 弱候选对某一个声音的判断不一致。
        return
    if scene == "three-fragmented":
        assert route == "mono:verified_fragment_remix" and len(tracks) == 3
        return
    assert len(tracks) == 4 and route == "mono:verified_four_speakers"
    assert all(
        t.render_mode is RenderMode.SEPARATED_STEM
        for t in tl.tracks
        if t.kind is TrackKind.SPEECH
    )
    refs = [sf.read(p, dtype="float32")[0] for p in sorted(q.glob("speech_*.wav"))]
    waves = [sf.read(p, dtype="float32")[0] for p in tracks]
    matrix = np.asarray([[si_sdr(v, r) for v in waves] for r in refs])
    ids, slots = linear_sum_assignment(-matrix)
    assert np.min(matrix[ids, slots]) > 8 and np.min(matrix[ids[:3], slots[:3]]) > 10
    if scene == "four-short":
        # 插话前后的输出里不许夹带别人的声音，短句的能量要几乎全落在自己的区间。
        active = np.flatnonzero(refs[3])
        span = slice(active[0], active[-1] + 1)
        short = waves[slots[3]]
        assert si_sdr(short[span], refs[3][span]) > 8
        assert np.sum(short[span] ** 2) > 0.99 * np.sum(short**2)
