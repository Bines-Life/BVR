"""验证会议式 turn 的判定：锚点分配、成对校验和条件切分都要经得起重复观测喵。

这些测试用构造出来的 `activity` 矩阵模拟 diarizer 的局部说话活动，
确保实现不会把「槽位碰巧对齐」误当成「真的是同一个人」。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer.conditioned_turns import _guide_activity
from bvr.decomposer.turn_observation import follow_cues, observed_turns
from bvr.decomposer.turn_sources import check_pairs


def test_anchor_assignment_survives_channel_permutation_but_not_swapped_words():
    """锚点分配要能容忍通道整体置换，但绝不能被中途互换的词骗过去。"""
    rate = 16000
    rng = np.random.default_rng(51)
    a, b = rng.normal(0, 0.08, (2, 3 * rate)).astype("float32")
    # a 只在 1~2 秒响，b 只在 0~1 秒响，两路语音在时间上互不重叠。
    a[rate : 2 * rate] = 0
    b[:rate] = 0
    y = np.stack((a, b))
    mix = y.sum(0)
    # 两个锚点分别指向第一秒和第二秒：第一秒该是 b，第二秒该是 a。
    anchors = np.stack(
        (
            np.arange(len(mix)) < rate,
            (np.arange(len(mix)) >= rate) & (np.arange(len(mix)) < 2 * rate),
        )
    )
    # 输出通道整体翻转顺序无所谓，只要波形和锚点对得上就行。
    np.testing.assert_array_equal(follow_cues(mix, y[::-1], anchors, rate), y)
    # 把前半个区间的两个通道对调，总和没变，但锚点对应的人已经错了。
    swap = y.copy()
    swap[:, rate // 2 : rate] = swap[::-1, rate // 2 : rate]
    assert follow_cues(mix, swap, anchors, rate) is None


@pytest.mark.parametrize("swap", [False, True])
def test_pair_validation_catches_a_local_swap_even_when_sums_and_global_order_agree(
    swap,
):
    """就算两路之和与全局顺序都一致，局部对调也必须被成对校验抓出来。"""
    rng = np.random.default_rng(53)
    rate = 16000
    voices = rng.normal(0, 0.06, (2, 6 * rate)).astype("float32")
    mix = voices.sum(0)
    target = voices.copy()
    if swap:
        # 只在 1~1.5 秒把两路对调，整体相加依旧等于 mix。
        target[:, rate : rate + rate // 2] = voices[::-1, rate : rate + rate // 2]
    np.testing.assert_array_equal(target.sum(0), mix)

    def separate(query):
        """假分离器：先确认送进来的是原 mix，然后固定返回反序的两路声源。"""
        np.testing.assert_array_equal(query, mix)
        return voices[::-1]

    # 分离器固定返回 voices 的逆序；目标没被局部对调时才该通过校验。
    engine = SimpleNamespace(
        sample_rate=rate, _pair_separator=SimpleNamespace(separate=separate)
    )
    assert check_pairs(engine, mix, target, np.ones_like(target)) is (not swap)


def test_three_acoustic_slots_on_an_old_mixture_are_not_three_people_without_repeatable_turns():
    """旧混音里出现三个声学槽位，但 turn 不可重复时，不能直接当成三个人。"""
    rate = 16000
    # 120 帧、每帧 400 采样；0 号槽位活跃在前 60 帧，1 号在 35~95 帧，2 号从 75 帧到末尾。
    centers = (np.arange(120) + 0.5) * 400

    def activity(_, offset):
        """假 diarizer 的局部活动矩阵；offset 为真时把后两个槽位互换顺序。"""
        rows = np.zeros((1, 120, 3))
        rows[0, :60, 0] = 1
        rows[0, 35:95, 1] = 1
        rows[0, 75:, 2] = 1
        if offset:
            rows[0, :, 1:] = rows[0, :, 1:][::-1]
        return rows, centers.astype(int), 0.025

    engine = SimpleNamespace(
        sample_rate=rate,
        config=SimpleNamespace(max_speakers=5),
        _diarizer=SimpleNamespace(local_activity=activity),
    )
    assert observed_turns(engine, np.ones(48000, "float32"), 3) is None


def test_conditioned_split_requires_the_same_single_voice_on_every_read():
    """条件切分要求每次读取都指向同一个单独声部，换个槽位就不认了。"""
    rate = 16000
    centers = np.arange(100) * 640
    hop = 0.04

    def activity(_, offset):
        """假 diarizer：前 30 帧里，offset 为假时是 1 号槽位响，为真时换成 2 号槽位。"""
        rows = np.zeros((3, 100, 3))
        rows[0, :, :] = 1
        rows[1:, :, 0] = 1
        rows[1 if not offset else 2, :30, 1] = 1
        return rows, centers, hop

    engine = SimpleNamespace(
        sample_rate=rate, _diarizer=SimpleNamespace(local_activity=activity)
    )
    # 两份 guide 用同一段波形，若两次读取给出不同的单一声部，就不算可条件切分。
    x = np.zeros(4 * rate, "float32")
    guides = [SimpleNamespace(audio=x), SimpleNamespace(audio=x)]
    assert _guide_activity(engine, x, guides) is None
