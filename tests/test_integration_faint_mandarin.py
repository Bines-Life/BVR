"""用真实人声、音乐和人工衰减过的旧片段做的组件测试喵。"""

import os
from pathlib import Path

import pytest

from bvr import Decomposer, DecompositionConfig


@pytest.mark.integration
def test_restore_faint_clips_but_leave_complete_ones_and_interruptions_alone(
    monkeypatch,
):
    """验证只补回被削弱的片段，完整片段和被打断的片段都不能被改动。"""
    # 需要本地普通话录音和离线分离模型，缺了就跳过。
    sources, models = (
        os.environ.get(k) for k in ("BVR_MANDARIN_SOUNDTRACK_SOURCES", "BVR_MODELS_DIR")
    )
    if not sources or not models:
        pytest.skip("requires local Mandarin recordings and offline separators")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mandarin_faint_turns import probe

    engine = Decomposer(
        DecompositionConfig(auto_download=False, num_threads=2), models_dir=models
    )
    # 两个真正被削弱的样本，各配一个 -complete 完整版，再加两种干扰情形。
    positives = {"hold-c-soft", "hold-d-thin"}
    cases = (
        positives
        | {k + "-complete" for k in positives}
        | {"hold-c-different", "hold-d-sung"}
    )
    rows = probe(engine, Path(sources), selected=cases)
    assert rows.keys() == cases
    for key, row in rows.items():
        assert row["unowned_peak"] == 0
        if key in positives:
            # 补回的说话声要够明显，同时不能顺带把背景人声一起捞上来喵。
            assert (
                row["added_spoken"] > 0.08 and row["backing_to_spoken_added_rms"] < 0.2
            )
        else:
            assert not row["edited"]
