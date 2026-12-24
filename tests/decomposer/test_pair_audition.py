"""说话人数量不能从返回了多少个输出槽位反推出来喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.pair_audition import _response
from bvr.decomposer.peel_coverage import high_peels, retains_guides


def test_held_out_waveform_cannot_choose_its_own_permutation():
    """留出来的测试波形不能替模型自己挑排列顺序。"""
    rate = 16000
    rng = np.random.default_rng(35)
    a, b, c, d = rng.normal(size=(4, rate)).astype("float32")
    gap = 160
    zeros = np.zeros_like(a)
    pause = np.zeros(gap, dtype="float32")

    def model(first, second):
        """假分离模型：开头放 a/b 和静音，把两个候选按传入顺序放到结尾的 cue 槽位。"""
        return np.stack(
            [
                np.concatenate((a, pause, zeros, pause, first)),
                np.concatenate((zeros, pause, b, pause, second)),
            ]
        )

    targets = np.stack((c, d))
    # 模型整体可以选任意顺序，但在不重叠的测试半段上，两个 cue 槽位必须守住各自的主人。
    assert np.array_equal(
        _response(model(c, d)[::-1], a, b, gap, c + d, targets, rate), targets
    )
    assert _response(model(d, c), a, b, gap, c + d, targets, rate) is None
    # 把 c 的前三分之一换成 d，整体相似度还在，但局部已经串了。
    slipped = c.copy()
    slipped[: rate // 3] = d[: rate // 3]
    assert _response(model(slipped, d), a, b, gap, c + d, targets, rate) is None


def test_a_real_extra_voice_in_the_peeled_high_band_is_not_accounted_for_by_silence():
    """高频带里真实多出来的声部，不能靠静音把它糊弄过去。"""
    rate = 16000
    t = np.arange(2 * rate) / rate

    def tone(hz):
        """生成一段 2 秒的纯音，用来拼频分多址的假声源。"""
        return np.sin(2 * np.pi * hz * t).astype("float32")

    # 四个 160~730 Hz 的基频源，外加 5300 Hz 的高频 extra。
    src = np.stack([tone(f) for f in (160, 340, 580, 730)])
    extra = 0.1 * tone(5300)
    # 三个 guide 来自 sepformer，两个盲剥离 guide 位于高频带，且强度差 0.3 倍。
    guides = [
        SimpleNamespace(audio=z, origins=("sepformer:sepformer_3mix",)) for z in src[:3]
    ]
    guides.extend(
        SimpleNamespace(audio=z, origins=("voxlock:blind_peel",))
        for z in [extra, 0.3 * extra]
    )
    # 三个视图完全相同，排除视图差异的干扰。
    views = np.repeat(src[:, None], 3, axis=1)
    assert high_peels(guides, rate)
    assert not retains_guides(src.sum(0) + extra, guides, src, views, rate)
    # 把最后一个 guide 换成 480 Hz 的低频纯音，它就不再满足高频剥离条件。
    guides[-1] = SimpleNamespace(audio=tone(480), origins=("voxlock:blind_peel",))
    assert not high_peels(guides, rate)


def test_reduction_checks_upper_band_even_when_full_waveforms_and_mix_agree():
    """就算完整波形和混音都对得上，归约检查也得再看一眼高频带。"""
    from bvr.decomposer.peel_coverage import _upper_band_agrees

    rate = 16000
    t = np.arange(rate) / rate
    # 四路基频 211~520 Hz，另加一层 4500~4800 Hz、振幅 0.025 的极细高频成分。
    src = np.sin(2 * np.pi * np.array([211, 310, 405, 520])[:, None] * t)
    src += 0.025 * np.sin(2 * np.pi * np.arange(4500, 4900, 100)[:, None] * t)
    views = np.repeat(src[:, None], 3, axis=1)
    assert _upper_band_agrees(src, views, rate)
    # 每条波形的相关系数仍高于 .99，每对之和也精确相等，
    # 但有一路独立解码把第五个声部 6050 Hz 判给了对手。
    fifth = 0.07 * np.sin(2 * np.pi * 6050 * t)
    src[0] += fifth
    views[0] += fifth
    views[0, 0] -= fifth
    views[1, 0] += fifth
    assert np.corrcoef(src[0], views[0, 0])[0, 1] > 0.99
    assert not _upper_band_agrees(src, views, rate)
