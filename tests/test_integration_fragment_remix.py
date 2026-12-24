"""拿独立 LibriMix 朗读者校验未知人数下的真实 WAV 喵。"""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr import Decomposer, DecompositionConfig, TrackKind
from bvr.evaluation.separation import permutation_metrics, si_sdr


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "key", "thresholds", "unchanged"),
    [
        ("original", "BVR_REMIX_FIXTURES", (13, 18), ((2, 1),)),
        (
            "three-fragmented",
            "BVR_REMIX_TRIPLET_FIXTURES",
            (12, 13, 13),
            ((0, 0), (2, 2)),
        ),
    ],
)
def test_reassemble_without_sacrificing_other_readers(
    tmp_path, name, key, thresholds, unchanged
):
    """验证片段重混能把拼回来的朗读者对齐，同时不碰其他已经正确的分轨。"""
    root = os.environ.get(key)
    if not root or os.environ.get("BVR_RUN_INTEGRATION") != "1":
        pytest.skip(
            "requires fragment_remixes.py fixtures and installed separation models"
        )
    q = Path(root) / name
    read = lambda p: sf.read(p, dtype="float32")[0]
    mix = read(q / "mix.wav")
    refs = [read(f) for f in sorted(q.glob("speech_*.wav"))]
    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2),
        models_dir=os.environ.get("BVR_MODELS_DIR"),
    )
    # 先关掉 wideband 模型跑一版基线，再恢复它跑一版，前后对照喵。
    witness = engine._wideband
    assert witness is not None and witness.available
    engine._wideband = None
    old = engine.decompose((mix, 16000), tmp_path / "old")
    engine._wideband = witness
    new = engine.decompose((mix, 16000), tmp_path / "new")
    paths = [
        [tmp_path / n / t.file for t in tl.tracks if t.kind is TrackKind.SPEECH]
        for n, tl in [("old", old), ("new", new)]
    ]
    assert len(paths[0]) == 4 and len(paths[1]) == len(refs) == len(thresholds)
    assert new.metadata["separation_route"] == "mono:verified_fragment_remix"
    old_waves = [read(f) for f in paths[0]]
    waves = [read(f) for f in paths[1]]
    order = permutation_metrics(mix, waves, refs, compute_audio_metrics=False)[-1]
    # 旧基线根本分不出 0 号参考之外的任何一条，正好说明新路线确实在干活。
    assert max(si_sdr(z, refs[0]) for z in old_waves) < 2
    for k, ref, minimum in zip(order, refs, thresholds, strict=True):
        assert si_sdr(waves[k], ref) > minimum
    # unchanged 里列出的 (旧序号, 新序号) 必须逐字节相同，不能顺手把好轨也重渲染了。
    for before, after in unchanged:
        assert paths[0][before].read_bytes() == paths[1][after].read_bytes()
    assert all(np.isfinite(s).all() for s in waves)
