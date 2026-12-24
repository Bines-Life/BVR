"""别为了凑齐三个已知声部的频谱就多花一个声源，这条边界得守住喵。"""

from itertools import cycle

import numpy as np

from bvr.decomposer.band_ownership import supported_bands
from bvr.decomposer.wideband_merge import _loses_phrase
from bvr.separation.wideband import WidebandSeparator


def test_contested_high_sound_remains_in_residual_while_owned_consonant_is_kept():
    """验证有归属的辅音被保留，而归属存疑的高频声留在 residual 里。"""
    rate = 16000
    t = np.arange(2 * rate) / rate

    def tone(freq, gain):
        """生成指定频率和增益的正弦音，float32 输出。"""
        return (gain * np.sin(2 * np.pi * freq * t)).astype("float32")

    # 三个低频声部当作已确认的说话人，own 是自有高频，outsider 是外来高频
    low = np.stack([tone(f, 0.12) for f in (600, 900, 1300)])
    own, outsider = tone(5100, 0.03), tone(6550, 0.04)
    mix = low.sum(axis=0) + own + outsider
    permutations = cycle(([2, 0, 1], [1, 2, 0], [1, 0, 2]))

    class Witness:
        """假分离器：检测哪些声部在场，并把 outsider 错塞进一个空闲输出。"""

        def separate(self, x):
            """按输入里激活的声部返回三路输出，故意轮换顺序考验对齐。"""
            active = [i for i, s in enumerate(low) if x @ s > 0.6 * (s @ s)]
            assert abs(x @ outsider / (outsider @ outsider) - 1) < 0.01
            outputs = np.zeros_like(low)
            outputs[active] = low[active]
            outputs[1] += own
            # 完整 mixture 会产生看似合理却错误的第三方归属；去掉一个声部后，
            # 空闲输出就会把 outsider 吃进去。
            free = [i for i in range(3) if i not in active]
            outputs[free[0] if free else 0] += outsider
            return outputs[next(permutations)]

    signals = supported_bands(mix, list(low), Witness(), rate)
    assert signals is not None
    assert np.max(np.abs(signals @ outsider) / (outsider @ outsider)) < 0.03
    assert (signals[1] @ own) / (own @ own) > 0.95
    residual = mix - signals.sum(axis=0)
    assert (residual @ outsider) / (outsider @ outsider) > 0.95


def test_older_offline_cache_needs_no_model_or_torch_import(tmp_path, monkeypatch):
    """验证离线且无模型缓存时不尝试下载、不导入 torch，separate 直接返回 None。"""
    def fail(*args, **kwargs):
        """一旦触发下载就报错，证明离线路径没去碰网络。"""
        raise AssertionError("must not try to download offline")

    monkeypatch.setattr("bvr.models.sync._download_asset", fail)
    witness = WidebandSeparator(tmp_path, download=False)
    assert not witness.available
    assert witness.separate(np.zeros(32000, dtype="float32")) is None
    assert not witness.available


def test_residual_change_checks_local_voice_loss_even_when_total_energy_is_small():
    """验证总能量很小时也会检查局部语音丢失，本地丢一段音节就该否决拆分。"""
    rate = 16000
    t = np.arange(rate * 4) / rate
    voice = np.sin(2 * np.pi * 500 * t).astype("float32")
    change = np.zeros_like(voice)
    # 丢掉一个音节的一部分就该否决拆分，哪怕同等幅度的无关信号不会
    phrase = slice(rate, rate + rate // 4)
    # 1400 Hz 的等幅无关信号：不算丢语音
    change[phrase] = 0.25 * np.sin(2 * np.pi * 1400 * t[phrase])
    assert not _loses_phrase(change, [voice], rate)
    # 同一位置换成 500 Hz 的语音成分：局部语音丢失，必须拦下
    change[phrase] = 0.25 * voice[phrase]
    assert _loses_phrase(change, [voice], rate)
