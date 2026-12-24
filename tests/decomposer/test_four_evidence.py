"""四个非空提案槽位不该被直接发布的反例合集，杂鱼主人别想蒙混过关喵。"""

import numpy as np

from bvr.decomposer.four_activity import _pairs_supported, explains


def test_overlap_from_two_other_people_cannot_validate_a_duplicate_slot():
    """验证别的两个人重叠不能替一个重复槽位作证，重叠得发生在该槽位自己身上。"""
    rate = 16000
    t = np.arange(2 * rate) / rate
    # 四路正弦，第 4 路与第 1 路同频，是重复提案
    waves = np.sin(2 * np.pi * np.array([130, 180, 230, 130])[:, None] * t)
    centers = np.arange(160, 2 * rate, 320)
    labels = np.zeros((11, len(centers), 3), dtype=bool)
    labels[:, :, 0] = True
    labels[0, :, 1] = True  # 未改动的 mixture 里本身就带重叠语音
    labels[5:, :, 1] = True
    labels[7, :, 1] = False  # 第 7 帧里 (0, 3) 只有一个人在读
    assert not _pairs_supported(waves, labels, centers, 0.02, rate)


def test_silence_outside_a_brief_takeover_is_not_evidence_of_overlap():
    """验证短暂接管之外全是静音，不能被当成重叠的证据。"""
    rate = 16000
    t = np.arange(2 * rate) / rate
    waves = np.sin(2 * np.pi * np.array([130, 180, 230, 310])[:, None] * t)
    # 第 1 路后半段静音，第 4 路前半段静音，只在中间短暂交错
    waves[0, rate:] = 0
    waves[3, :rate] = 0
    centers = np.arange(160, 2 * rate, 320)
    # 故意乐观的分段结果，但真实 track 并不支持这个说法
    labels = np.ones((11, len(centers), 2), dtype=bool)
    labels[1:5, :, 1] = False
    assert not _pairs_supported(waves, labels, centers, 0.02, rate)


def test_local_loss_in_a_quiet_turn_vetoes_good_global_reconstruction():
    """验证安静轮次里的局部能量丢失是否决项，哪怕全局重构误差很小。"""
    rate = 16000
    x = np.ones(4 * rate, dtype=np.float32)
    # 最后 0.5 秒从 1.0 降到 0.15，z 则把这半秒整个抹成 0
    x[-rate // 2 :] = 0.15
    z = x.copy()
    z[-rate // 2 :] = 0
    # 全局误差不到 10%，但局部已经丢了，必须否决
    assert np.linalg.norm(x - z) < 0.10 * np.linalg.norm(x)
    assert not explains(x, z[None], rate)
