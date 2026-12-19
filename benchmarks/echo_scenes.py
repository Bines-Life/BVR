"""Mix speech with shared or different acoustic paths; references are used only in scoring."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from stereo_dialogue import E1, E2, H1, H2, L1, RATE, pan, voice


def delay(x, seconds):
    return np.pad(x, (round(seconds * RATE), 0))


def wet(x, taps):
    return aligned_sum([x, *(gain * delay(x, t) for t, gain in taps)])


def align(xs):
    return [np.pad(x, (0, max(map(len, xs)) - len(x))) for x in xs]


def aligned_sum(xs):
    return sum(align(xs))


def cases(src, rir):
    a, b = voice(src, E1, 0, 0.065), voice(src, E2, 0, 0.05)
    c, d = voice(src, H1, 0, 0.062), voice(src, H2, 0, 0.048)
    short = voice(src, "4446-2273-0017.flac", 0, 0.055)
    long = voice(src, L1, 0, 0.065)
    taps = [(0.04, 0.32), (0.11, -0.16), (0.23, 0.21)]
    one = [(0.18, 0.4)]
    for name, dry, filters in [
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
    for name, dry in [
        ("one-recorded-room", [short]),
        ("two-recorded-room", [a, delay(b, 0.45)]),
    ]:
        refs = align([fftconvolve(x, rir) for x in dry])
        yield name, sum(refs), refs
    # Direct sound and its reflection at different positions; the references
    # are the audible source images in the mid channel, including their tails.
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
    # A fixed delay can belong to just one of the people. The quieter voice is
    # never a reflection, even when it fits in a much louder speaker's phrase.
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
