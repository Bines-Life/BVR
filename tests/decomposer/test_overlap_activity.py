"""光看帧数可证明不了每个输出文件只装着一个人喵。"""

import numpy as np

from bvr.decomposer.activity_evidence import _supports_sources


def test_rejects_turn_swap_and_duplicate_during_a_real_overlap():
    """真实重叠期间，互换 turn 或者复制同一路输出都必须被拒绝。"""
    # 这段 mix 有一段很长的真实重叠：每个提议的 stem 都必须守住自己的局部槽位；
    # 同一个文件里前后两段不同人声，自重叠为零。
    labels = np.zeros((3, 240, 3), dtype=bool)
    labels[0, :, 0] = labels[0, 60:180, 1] = True
    labels[1, :, 2] = labels[2, 60:180, 0] = True
    assert _supports_sources(labels, 0.01, 2)
    # 第 1 路从 120 帧起把槽位从 2 号换成 1 号，等于中途换人。
    swapped = labels.copy()
    swapped[1, 120:, 2] = False
    swapped[1, 120:, 1] = True
    assert not _supports_sources(swapped, 0.01, 2)
    # 把整段 mix 复制两份，两个副本里都含第二个人，当然不算独立的两个人。
    labels[1:] = labels[0]
    assert not _supports_sources(labels, 0.01, 2)


def test_three_outputs_need_overlap_evidence_for_each_pair_at_the_same_times():
    """三路输出要求每一对都在同一时间段内拿出重叠证据。"""
    labels = np.zeros((7, 220, 3), dtype=bool)
    labels[:, :, 0] = True
    # 第 0、4、5、6 路在前 160 帧都带 1 号槽位，和 0 号槽位构成重叠对。
    labels[[0, 4, 5, 6], :160, 1] = True
    assert _supports_sources(labels, 0.01, 3)
    # 配对证据的总量一样，但第 6 路的证据挪到 160 帧之后，不在原来的重叠区间里了。
    labels[6, :60, 1] = False
    labels[6, 160:, 1] = True
    assert not _supports_sources(labels, 0.01, 3)


def test_optional_overlap_check_cannot_erase_an_already_verified_pair(monkeypatch):
    """可选的重叠检查不可用时，也不能把已经校验过的成对结果抹掉。"""
    from types import SimpleNamespace

    from bvr.decomposer import direct_sources as direct
    from bvr.errors import ModelError

    engine = SimpleNamespace(
        sample_rate=10, _diarizer=object(), config=SimpleNamespace(max_speakers=3)
    )
    mix = np.ones(40, dtype="float32")
    pair = [object(), object()]
    # 打桩：只有一个分离视图、成对分离直接给出 pair、三路路径不可用。
    monkeypatch.setattr(direct, "separation_views", lambda *_: [mix])
    monkeypatch.setattr(direct, "independent_window", lambda *_, **kw: pair)
    monkeypatch.setattr(direct, "anchored_three", lambda *_: None)

    def unavailable(*args):
        """模拟重叠观测不可用：一调用就抛 `ModelError`。"""
        raise ModelError("unavailable inference")

    monkeypatch.setattr(
        "bvr.decomposer.activity_evidence.stable_observations", unavailable
    )
    # 成对分离已经成功，后面可选的 stable_observations 失败应该被忽略。
    selected, _ = direct.direct_sources(engine, mix, [], 2)
    assert selected is pair
