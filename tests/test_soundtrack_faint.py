"""独立锚点必须互相一致，共享的 speech 估计也得确实落在残差里喵。"""

import numpy as np

from bvr.decomposer.soundtrack_faint import _matched_lane, _shared_residual


def test_reject_lane_swap_or_duplicate_across_anchors():
    """跨锚点比对时，lane 顺序反了、某段被掉包、或者两条 lane 几乎一样，都要判成 None。"""
    rng = np.random.default_rng(19)
    speaker, rival = rng.standard_normal((2, 2000)).astype("float32")
    # 左右两段分开校验，中间留空，方便构造「只有一段被换掉」的情形。
    left, right = slice(0, 800), slice(1200, 2000)
    # 顺序反了没关系，能认出 speaker 就行；极弱的那条也不该被误选。
    assert _matched_lane([rival, speaker], speaker, [left, right]) is speaker
    assert _matched_lane([0.01 * speaker, speaker], speaker, [left, right]) is speaker
    swapped = [z.copy() for z in (speaker, rival)]
    swapped[0][right], swapped[1][right] = rival[right], speaker[right]
    assert _matched_lane(swapped, speaker, [left, right]) is None
    # 两条 lane 都像 speaker，分不清谁是谁，宁可拒掉。
    assert _matched_lane([speaker, 0.8 * speaker], speaker, [left, right]) is None


def test_only_the_shared_in_phase_component_can_move_from_background():
    """只有两路里同相共享的那部分能从 background 挪走，异相成分和别的音一律不动。"""
    t = np.arange(16000) / 16000
    # 三个不同频率的正弦当已知成分，用最小二乘反解挪走的比例。
    wave = lambda f: (0.1 * np.sin(2 * np.pi * f * t)).astype("float32")
    speech, bed, wrong = map(wave, (500, 1500, 2900))
    prior = 0.25 * speech
    bg = 0.75 * speech + bed + wrong
    move = _shared_residual(speech + wrong, speech - wrong, prior, bg)
    gains = np.linalg.lstsq(np.stack([speech, bed, wrong], axis=1), move, rcond=None)[0]
    # speech 成分应挪回约 0.75 的缺口，bed 和 wrong 的增益必须近乎零。
    assert 0.68 < gains[0] < 0.80 and np.max(abs(gains[1:])) < 0.01
    # background 里根本没有 speech 时，输出能量应小到可以忽略。
    absent = _shared_residual(speech, speech, prior, bed)
    assert np.linalg.norm(absent) < 0.015 * np.linalg.norm(bed)
