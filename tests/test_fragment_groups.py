"""重构总和再漂亮，也不足以成为删掉某个说话人的证据喵。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.fragment_evidence import complementary, same_talker, single_voices
from bvr.decomposer.fragment_groups import owners
from bvr.decomposer.types import _SpeechCandidate


def track(x, name=None):
    """把一段波形包成候选轨，固定一个 0～2 秒、置信 1.0 的探测结果方便比对。"""
    return _SpeechCandidate(x, ((0.0, 2.0, 1.0),), np.ones(2), 1.0, (), speaker_id=name)


def test_group_assignment_preserves_every_identity_and_rejects_mixed_old_track():
    """验证严格的一一归属能跑通，而身份混杂、含歧义或抵消的旧轨都必须被拒。"""
    a, b = np.random.default_rng(10).normal(size=(2, 2000))
    proposal = [track(b, "B"), track(a, "A")]
    first, second = np.split(a, 2)
    # 旧的 0 号轨只对上 A 的前半段，2 号轨补上后半段，正好拼回 A 喵。
    old = [
        track(np.pad(first, (0, 1000)), "A"),
        proposal[0],
        track(np.pad(second, (1000, 0))),
    ]
    assert owners(old, proposal) == [1, 0, 1]
    assert owners([*old[:2], replace(old[2], speaker_id="C")], proposal) is None
    # a + b 混了两个人，身份无法唯一确定，必须整组拒收。
    assert owners([*old[:2], track(a + b)], proposal) is None
    assert (
        owners([*old[:2], replace(old[2], identity_ambiguous=True)], proposal) is None
    )
    # 负的 b 与正 b 相互抵消，拼不出任何有效归属喵。
    assert owners([*old, track(-b)], proposal) is None


def test_additive_group_rejects_a_cancelled_utterance():
    """验证两组片段相加能还原参考，但夹进一段自相抵消的杂音就算不上互补喵。"""
    x, other = np.random.default_rng(2).normal(size=(2, 4800))
    a, b = np.split(x, 2)
    pieces = [np.pad(a, (0, len(b))), np.pad(b, (len(a), 0))]
    assert complementary(pieces, x, 1000)
    # other 前后两段各自清零，只剩中间一截；一加一减正好抵消却污染了两条片段。
    other[:1800] = other[2400:] = 0
    assert not complementary([pieces[0] + other, pieces[1] - other], x, 1000)


def test_a_short_exclusive_word_cannot_disappear_into_a_longer_speaker():
    """验证只属于某人的短词不能被并进更长的说话人里悄悄吞掉。"""
    first, second, short = np.zeros((3, 2600))
    # 三条互不重叠的方波：first 占前 1000 点，second 占中段，short 只占最后 400 点喵。
    first[:1000] = second[1000:2200] = short[2200:] = 0.03
    embedder = SimpleNamespace(embed=lambda x, rate: np.ones(2))
    engine = SimpleNamespace(sample_rate=1000, _embedder=embedder)
    assert not same_talker(
        engine, [first, second, short], first + second + short, [], True
    )


def test_matching_long_phrases_do_not_excuse_an_omitted_word():
    """验证长句都对得上也没用，提案里被挖空的 0.3 秒小词照样要判不合格。"""
    a, b = np.zeros((2, 2400))
    # a 只占前半，b 只占后半，拼起来刚好无缝；但提案在 300～600 点处被挖了个洞喵。
    a[:1200] = b[1200:] = 0.04
    proposal = a + b
    proposal[300:600] = 0
    e = SimpleNamespace(sample_rate=1000)
    assert not same_talker(e, [a, b], proposal, [], False)


@pytest.mark.parametrize("extra_slot", [False, True])
def test_a_second_talker_in_the_last_window_vetoes_a_join(extra_slot):
    """验证最后一个窗口里若冒出第二个说话人，就要一票否决这次合并。"""
    seen = []

    def local_activity(signals, offset):
        """桩函数：记录窗口长度，第 1 槽前 65 帧常亮，可按用例额外点亮第 2 槽。"""
        seen.append(len(signals[0]))
        labels = np.zeros((2, 100, 3), dtype=bool)
        labels[:, :65, 1] = True
        if extra_slot and len(seen) == 3:
            labels[1, 65:90, 2] = True
        return labels, None, 0.08

    e = SimpleNamespace(
        sample_rate=1000, _diarizer=SimpleNamespace(local_activity=local_activity)
    )
    # extra_slot 为真时结果是空元组，不为真时才有单说话人结果，正好互为真假喵。
    assert single_voices(e, [np.ones(16000)] * 2) != extra_slot
    # 每次探测都把长度截到 8000 点，一共问了三轮。
    assert seen == [8000] * 3
