"""turn 补全与有声残差的小用例：空隙判定、暂停不触发、异音干扰要拒喵。"""

from types import SimpleNamespace

import numpy as np

from bvr.decomposer.soundtrack_completion import _gaps, complete_owned_turn
from bvr.decomposer.turn_completion_filter import compatible_vocal_image


def test_confirmed_intersection_excludes_a_different_track_or_song():
    """只有确认区间和当前 owner 的 clip 交集才作数；被阻塞、有别的轨、或者有别人插话都不补。"""
    turn = SimpleNamespace(start=1, end=2.8, speaker=0)
    # 三元素 clip 是「起始、结束、置信度」，确认区间只和它部分重叠。
    clips = [(1.2, 1.6, 0.9), (1.9, 2.35, 0.9)]
    src = SimpleNamespace(clips=clips)
    confirmed = [(1.18, 1.62), (1.91, 2.4)]

    def gaps(tracks, confirmed, turns=(turn,), blocked=()):
        """把 `_gaps` 包一层并转成列表，顺便固定最小长度参数为 5 帧。"""
        return list(_gaps(tracks, confirmed, turns, blocked, 5))

    [(owner, _, _, anchors, spans)] = gaps([src], confirmed)
    # anchors 是确认区间裁到 clip 之后的结果；尾部 2.35~2.8 是待补的空隙。
    assert owner == 0 and anchors == [(1.2, 1.6), (1.91, 2.35)]
    assert (2.35, 2.8) in spans
    # 确认区间没落在任何 clip 里、被 blocked 挡住、多出另一条轨、或者有别人说话，都该返回空。
    assert not gaps([src], [(1.2, 1.6), (2.3, 2.7)])
    assert not gaps([src], confirmed, blocked=[(2.5, 3)])
    assert not gaps([src, SimpleNamespace(clips=[(2.6, 2.61, 0.5)])], confirmed)
    assert not gaps(
        [src], confirmed, [turn, SimpleNamespace(start=2.4, end=2.7, speaker=1)]
    )


def test_single_track_with_a_pause_does_not_trigger_a_model_or_create_a_speaker():
    """只有一条轨、中间只是停顿：不该加载模型，也不该凭空多出说话人，原对象要原样返回。"""
    mix = np.zeros(48000, np.float32)
    original = [SimpleNamespace(clips=((0, 0.6, 0.9), (1.0, 1.4, 0.9)))]
    background = np.ones_like(mix)
    tracks, bg, new = complete_owned_turn(
        SimpleNamespace(sample_rate=16000),
        mix,
        original,
        background,
        [(0, 0.6), (1, 1.4)],
        [],
    )
    assert tracks is original and bg is background and not new


def test_higher_energy_earlier_in_a_word_must_not_hide_a_later_vocal_intruder():
    """词的前半段能量更高，也不能盖住后半段才进来的异音干扰，整体必须判不兼容。"""
    rate = 16000
    t = np.arange(rate) / rate
    target = np.sin(2 * np.pi * 400 * t).astype("float32")
    # 后半段把目标压到 0.3 倍，模拟前重后轻的词。
    target[3 * rate // 4 :] *= 0.3
    rival = np.sin(2 * np.pi * 930 * t).astype("float32") * 0.8
    rival[: 3 * rate // 4] = 0
    bed = 0.2 * np.sin(2 * np.pi * 170 * t).astype("float32")

    def check(dry):
        """拿固定的 dry/bed 对拼一个假 engine，看目标与干声是否兼容。"""
        engine = SimpleNamespace(
            sample_rate=rate, _music=SimpleNamespace(separate=lambda mix, r: (dry, bed))
        )
        return compatible_vocal_image(engine, dry + bed, 0, target)

    assert check(target)
    combined = target + rival
    # 先确认合成信号整体和目标余弦相似度够高（0.83 以上），再断言检查函数仍能揪出干扰。
    assert (
        float(combined @ target) / (np.linalg.norm(combined) * np.linalg.norm(target))
        > 0.83
    )
    assert not check(combined)


def test_voiced_mask_attenuates_an_off_pitch_source_without_generating_a_tone():
    """有声掩码对音高不对的干扰只能衰减、不能自己造出音调，纯噪声则应输出全零。"""
    from bvr.decomposer.voiced_residual import sustained_voice

    rate = 16000
    t = np.arange(2400) / rate
    # 音高缓慢滑动（约 190~198 Hz），独立的对手不共享它的谐波；固定频率的 notch 会漏掉滑音。
    phase = 2 * np.pi * (190 * t + 25 * t * t)
    voice = sum(np.sin(i * phase) / i for i in (1, 2, 3, 4)).astype("float32")
    rival = np.sin(2 * np.pi * 307 * t).astype("float32")
    wave = sustained_voice(voice + 0.18 * rival, rate)
    gain = np.linalg.lstsq(np.stack((voice, rival), 1), wave, rcond=None)[0]
    # 主音保留七成以上，对手成分压到 0.03 以下。
    assert gain[0] > 0.70 and abs(gain[1]) < 0.03
    noise = np.random.default_rng(37).standard_normal(len(t)).astype("float32")
    assert not np.any(sustained_voice(noise, rate))
