"""想拿没变化的能量和局部对调冒充稳定归属？哼，做梦喵。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.subset_audition import corroborated_pairs


class Oracle:
    """按查询音频里能听到的参考波形返回结果，槽位顺序还会变来变去喵。"""

    def __init__(self, voices, size, duplicate=False):
        """记下参考声源矩阵、要返回的路数和是否开启复制最后一个槽位的偷懒模式喵。"""
        self.voices = voices
        self.size = size
        self.duplicate = duplicate

    def separate(self, query):
        """对查询做最小二乘投影，取能量最大的 size 路输出；duplicate 时把最后一路复制成第一路喵。"""
        gains = np.linalg.lstsq(self.voices.T, query, rcond=None)[0]
        ids = np.argsort(abs(gains))[-self.size :]
        out = self.voices[ids] * gains[ids, None]
        # duplicate 模式模拟模型偷懒，把最后一个槽位也当成第一个声源。
        if self.duplicate:
            out[-1] = out[0]
        return out


@pytest.mark.parametrize("damage", [None, "half", "syllable", "duplicate", "one-model"])
def test_pairs_need_local_ownership_and_two_independent_models(damage):
    """只有总能量守恒不够，局部归属也要对，而且得有两个独立模型互相印证喵。"""
    sr = 16000
    rng = np.random.default_rng(29)
    voices = rng.normal(0, 0.1, size=(4, 2 * sr + 911)).astype("float32")
    mix = voices.sum(axis=0)
    claimed = voices.copy()
    if damage in ("half", "syllable"):
        # 后半段或仅仅三分之一秒里把两个声源互换：总和不变，但局部归属已经错了。
        start = len(mix) // 2
        stop = start + sr // 3 if damage == "syllable" else len(mix)
        claimed[[1, 2], start:stop] = voices[[2, 1], start:stop]
        np.testing.assert_allclose(claimed.sum(0), mix, atol=1e-7)
    if damage == "duplicate":
        # 把两路都写成二者的平均值，能量还是守恒的，但已经不是各自的声源。
        claimed[1] = claimed[2] = (voices[1] + voices[2]) / 2
    pair = Oracle(voices, 2)
    tri = Oracle(voices, 3, duplicate=damage == "one-model")
    assert corroborated_pairs(mix, claimed, pair, tri, tri, sr) == (damage is None)


def test_unavailable_optional_models_do_not_change_the_export(tmp_path):
    """可选模型不可用或条件不满足时，结果应当保持 None，别硬跑出来一份坏导出喵。"""
    from bvr import DecompositionConfig
    from bvr.decomposer.subset_recovery import recover_subsets
    from bvr.separation.wideband import WidebandSeparator

    engine = SimpleNamespace(
        config=DecompositionConfig(),
        sample_rate=16000,
        _music_first_state=None,
        _diarizer=object(),
        _semantic=object(),
        _blind_separator=object(),
        _pair_separator=WidebandSeparator(tmp_path, False, sources=2),
    )
    assert (
        recover_subsets(
            engine,
            np.zeros(32000),
            [SimpleNamespace(speaker_id=None, identity_ambiguous=False)],
        )
        is None
    )


def test_ordinary_unknown_count_does_not_run_extra_models(monkeypatch):
    """普通的未知人数场景不该触发密集对话的额外子集恢复搜索喵。"""
    from bvr import DecompositionConfig
    from bvr.decomposer import mono_consensus

    monkeypatch.setattr(mono_consensus, "_recover_sources", lambda *args: None)
    monkeypatch.setattr(
        mono_consensus,
        "recover_subsets",
        lambda *args: pytest.fail("crowded search was not requested"),
    )
    engine = SimpleNamespace(config=DecompositionConfig())
    x = np.ones(32000, dtype="float32")
    assert mono_consensus.recover_mono(engine, x, [object()], x) is None
