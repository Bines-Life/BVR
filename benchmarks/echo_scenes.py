"""把语音和共享或不同的声学路径混起来，参考轨只在打分时用，杂鱼主人别偷看喵。"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from stereo_dialogue import E1, E2, H1, H2, L1, RATE, pan, voice


def delay(x, seconds):
    """在前面补零，把整段音频往后推指定秒数模拟延迟到达喵。"""
    return np.pad(x, (round(seconds * RATE), 0))


def wet(x, taps):
    """按 (延迟秒数, 增益) 抽头列表加回声并求和，得到带混响的湿声喵。"""
    return aligned_sum([x, *(gain * delay(x, t) for t, gain in taps)])


def align(xs):
    """把多条长短不一的参考轨尾部补零到同一长度，方便逐样本相加喵。"""
    return [np.pad(x, (0, max(map(len, xs)) - len(x))) for x in xs]


def aligned_sum(xs):
    """先对齐长度再求和，避免广播时长度不一致报错喵。"""
    return sum(align(xs))


def cases(src, rir):
    """默认场景集：单/双人、共享或不同延迟与反射、以及真实房间卷积，输出 (名字, 混音, 参考轨列表) 喵。"""
    a, b = voice(src, E1, 0, 0.065), voice(src, E2, 0, 0.05)
    c, d = voice(src, H1, 0, 0.062), voice(src, H2, 0, 0.048)
    short = voice(src, "4446-2273-0017.flac", 0, 0.055)
    long = voice(src, L1, 0, 0.065)
    taps = [(0.04, 0.32), (0.11, -0.16), (0.23, 0.21)]
    one = [(0.18, 0.4)]
    for name, dry, filters in [
        # 每一项说明见行尾：单条延迟、单条多抽头反射、两人共享同一延迟/同一组反射喵。
        ("one-delay", [long], [one]),
        ("one-reflections", [short], [taps]),
        ("two-same-delay", [a, delay(b, 0.45)], [one, one]),
        ("two-same-reflections", [a, delay(b, 0.45)], [taps, taps]),
        ("two-other-voices", [c, delay(d, 0.35)], [[(0.134, -0.46)]] * 2),
        ("two-different-rooms", [a, delay(b, 0.45)], [one, [(0.095, -0.37)]]),
        ("two-alternating", [c, delay(b, len(c) / RATE + 0.25)], [taps, taps]),
        ("three-same-delay", [a, delay(b, 0.35), delay(short, 0.85)], [one] * 3),
        ("one-other-voice", [b], [[(0.087, -0.42), (0.147, 0.24)]]),
        ("two-dry", [a, delay(b, 0.45)], [[], []]),
        ("one-dry", [short], [[]]),
    ]:
        refs = align([wet(x, h) for x, h in zip(dry, filters, strict=True)])
        yield name, sum(refs), refs
    # 真实房间：把每条干声和固定 RIR 做卷积，输出尾部自然带长拖尾喵。
    for name, dry in [
        ("one-recorded-room", [short]),
        ("two-recorded-room", [a, delay(b, 0.45)]),
    ]:
        refs = align([fftconvolve(x, rir) for x in dry])
        yield name, sum(refs), refs
    # 直达声和它的反射位于不同声像位置，参考信号取中声道能听到的源像及其拖尾喵。
    for name, dry in [
        ("stereo-one-delay", [long]),
        ("stereo-two-delay", [a, delay(b, 0.45)]),
    ]:
        direct = align(dry)
        refs = [wet(x, one) for x in direct]
        mix = sum(
            pan(*align([x, 0.4 * delay(x, 0.18)]), pos, -0.65)
            for x, pos in zip(direct, (0.7, -0.35)[: len(direct)], strict=True)
        )
        yield name, mix, refs


def challenge_cases(src, rir):
    """挑战场景：固定延迟只属于其中一人，小声插话也不能被当成别人的反射喵。"""
    # 固定的延迟可以只属于某一个人；轻声旁白永远不算反射，哪怕它正好落在更响的人的句子里。
    long = voice(src, L1, 0, 0.065)[: 6 * RATE]
    short = voice(src, "1580-141083-0051.flac", 0, 0.023)
    other = voice(src, "260-123440-0006.flac", 0, 0.053)
    taps = [(0.147, 0.47)]
    for name, refs in [
        ("quiet-interjection", [wet(long, taps), delay(short, 1.31)]),
        ("quiet-same-room", [wet(long, taps), wet(delay(short, 1.31), taps)]),
        (
            "echo-changes-at-cut",
            [
                np.concatenate(
                    [
                        wet(long[: 3 * RATE], [(0.105, 0.41)]),
                        wet(long[3 * RATE :], [(0.20, -0.36)]),
                    ]
                )
            ],
        ),
        ("room-plus-delay-one", [wet(fftconvolve(other, rir), taps)]),
        (
            "room-plus-delay-two",
            [wet(fftconvolve(x, rir), taps) for x in (other, delay(short * 2, 0.2))],
        ),
    ]:
        refs = align(refs)
        yield name, sum(refs), refs


def unseen_cases(src, rir):
    """留出的未知场景：用三个未参与校准的说话人构造双人/三人、干声/反射/房间组合喵。"""
    names = ("3575-170457-0046.flac", "4507-16021-0031.flac", "5683-32879-0019.flac")
    a, b, c = [
        voice(src, fn, 0, g)[: 4 * RATE]
        for fn, g in zip(names, (0.065, 0.05, 0.045), strict=True)
    ]
    sources = (a, delay(b, 0.38), delay(c, 0.72))
    taps = [(0.091, 0.39), (0.207, -0.20)]
    for n, refs in [
        ("blind-two-dry", list(sources[:2])),
        ("blind-two-reflected", [wet(x, taps) for x in sources[:2]]),
        ("blind-three-dry", list(sources)),
        ("blind-one-reflected", [wet(c, taps)]),
        ("blind-two-room", [fftconvolve(x, rir) for x in sources[:2]]),
    ]:
        refs = align(refs)
        yield n, sum(refs), refs
