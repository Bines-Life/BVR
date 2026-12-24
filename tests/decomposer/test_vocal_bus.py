"""声轨路由要能把说话人和左右声道都解释清楚，才准替换已有语音喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.types import _SpeechCandidate
from bvr.decomposer.vocal_bus_evidence import (
    matches_observation,
    missing_activity,
    quiet_mask,
    side_explained,
    weak_bed,
)
from bvr.decomposer.vocal_bus_guides import retained_guides
from bvr.decomposer.vocal_bus_stereo import channel_estimate


def test_a_short_cue_cannot_hide_in_a_quiet_whole_program_bed():
    """短暂的提示音不能混在整段都很安静的伴奏床里，能量够小也不行喵。"""
    rate = 1000
    x = np.ones(60000, dtype="float32")
    bed = 0.02 * x
    x[:320] = 0.035
    bed[:320] = 0.025
    assert weak_bed(x, bed, rate)
    bed[20000:20320] = 0.80
    assert np.linalg.norm(bed) < 0.1 * np.linalg.norm(x)
    # 整体能量还是很低，但中间那一小段突然很响，就不算弱背景了。
    assert not weak_bed(x, bed, rate)
    assert not weak_bed(x * 0, bed * 0, rate)


def test_an_extra_slot_requires_more_than_a_boundary_frame_of_missing_overlap():
    """判定多出来一轨需要缺失重叠超过一帧边界，只缺一帧不算喵。"""
    rate = 1000
    a = np.ones(4000)
    b = 2 * a
    track = lambda x: SimpleNamespace(audio=x)
    full = list(map(track, (a, b)))
    lost = b.copy()
    lost[:160] = 0
    # 只缺开头 160 毫秒，不算缺失重叠；缺到 600 毫秒才算。
    assert not missing_activity([track(a), track(lost)], full, rate)
    lost[:600] = 0
    assert missing_activity([track(a), track(lost)], full, rate)
    # 只是顺序颠倒不算缺失。
    assert not missing_activity(full, list(reversed(full)), rate)


def test_cross_observation_cannot_swap_words_within_a_single_global_assignment():
    """同一套全局分配下，不同观测视角之间不能把词互相调包喵。"""
    rng = np.random.default_rng(163)
    s = rng.normal(0, 0.03, (3, 64000)).astype("float32")
    x = s.sum(0)
    # 三个视角里的声道顺序任意排列，但内容必须对应同一组源。
    views = [s[[1, 0, 2]], s[[2, 1, 0]], s]
    rate = 16000
    tracks = lambda sources: [SimpleNamespace(audio=z) for z in sources]
    assert matches_observation(x, tracks(s), views, rate)
    mixup = s.copy()
    sl = slice(3 * 5120, 4 * 5120)
    # 只在一个短时间片里把源 0 和源 1 对调，局部不匹配就该判失败。
    mixup[[0, 1], sl] = s[[1, 0], sl]
    assert not matches_observation(x, tracks(mixup), views, rate)


def test_changing_a_role_cannot_hide_a_short_word_in_a_long_quiet_mask():
    """换个角色不能把长静音区里藏着的短词给盖掉，替身也骗不过本喵。"""
    rate = 1000
    rendered = np.ones(4000)
    rendered[2000:2040] = 0
    source = rendered.copy()
    source[2000:2040] = 0.02
    assert quiet_mask(source, rendered, rate)
    # 把那一小段改成 0.35，能量仍然不到整体的 5%，但显然不是安静区了。
    source[2000:2040] = 0.35
    assert np.linalg.norm(source - rendered) < 0.05 * np.linalg.norm(source)
    assert not quiet_mask(source, rendered, rate)


def test_stereo_keeps_the_mid_sum_and_cannot_explain_an_unrelated_side_source():
    """立体声重建要保住中声道之和，而且别想着用一个无关的侧声道源来糊弄喵。"""
    rng = np.random.default_rng(71)
    s = rng.normal(0, 0.04, (3, 12000)).astype("float32")
    pan = np.array([0.55, -0.35, 0.06])[:, None]
    side = (s * pan).sum(0)
    g = np.stack([1 + pan, 1 - pan])[:, :, 0]
    obs = g[:, :, None] * s[None, :, :]
    x = s.sum(0)
    found = channel_estimate(x, side, obs, g, 16000)
    assert np.linalg.norm(x - found.sum(0)) < 1e-5 * np.linalg.norm(x)
    assert np.linalg.norm(s - found) < 1e-5 * np.linalg.norm(s)
    tracks = [SimpleNamespace(audio=z) for z in found]
    assert side_explained(side, tracks, x, 16000)
    # 往侧声道里塞一段没被任何轨道解释的噪声，就该判解释不了。
    side[:4000] += rng.normal(0, 0.06, 4000)
    assert not side_explained(side, tracks, x, 16000)


def test_a_matching_known_guide_is_retained_but_a_mixed_or_unknown_guide_is_not():
    """能对得上的已知 guide 要保留，身份不明或混了别人的就不要喵。"""
    from dataclasses import replace

    rng = np.random.default_rng(109)
    a, b = rng.normal(0, 0.04, (2, 8000)).astype("float32")

    def candidate(x, label):
        """造一条带 speaker_id 标签的候选轨，用来测 guide 保留规则喵。"""
        return _SpeechCandidate(
            x, ((0.0, 0.5, 0.95),), np.ones(4), 0.95, ("new",), speaker_id=label
        )

    ca, cb = candidate(a, "A"), candidate(b, None)
    prior = replace(ca, audio=0.99 * a, origins=("old",))
    saved, kept = retained_guides([prior], [cb, ca], 16000)
    assert kept and saved[1].audio is prior.audio
    # 没身份、身份有歧义、或者波形混进了别的源，三种情况都不能保留。
    for bad in (
        replace(prior, speaker_id=None),
        replace(prior, identity_ambiguous=True),
        replace(prior, audio=0.8 * a + 0.8 * b),
    ):
        assert not retained_guides([bad], [cb, ca], 16000)[1]


def test_only_independently_supported_quiet_edges_are_restored():
    """只有被其他独立证据支持的安静边缘才允许补回来，否则宁可留着空缺喵。"""
    from bvr.decomposer.vocal_bus_edges import supported_edges

    rate = 16000
    rng = np.random.default_rng(95)
    z = rng.normal(0, 0.003, 2 * rate).astype("float32")
    z[rate:] = rng.normal(0, 0.025, rate)
    ear = np.stack([1.6 * z, 0.4 * z])
    side = 0.6 * z
    # 较安静的那只耳朵证据不足，但侧声道测量仍能佐证主声部；再往后两边都跟它矛盾，就必须留空。
    ear[1, :rate] = -ear[1, :rate]
    side[rate // 2 : 3 * rate // 4] *= -1
    c = _SpeechCandidate(np.zeros_like(z), ((0.90, 2.0, 0.9),), np.ones(4), 0.9, ())
    result = supported_edges(c, z, ear, [1.6, 0.4], side, 0.6, rate, 10)
    assert np.linalg.norm(result.audio[int(0.80 * rate) : int(0.86 * rate)]) > 0
    assert not np.any(result.audio[int(0.55 * rate) : int(0.70 * rate)])
    assert not np.any(result.audio[: int(0.4 * rate)])
    assert np.array_equal(
        result.audio[rate : int(1.7 * rate)], z[rate : int(1.7 * rate)]
    )
