"""立体声恢复场景的回归测试喵：左右声道不同声像就是拆轨的证据。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from bvr import DecompositionConfig
from bvr.audio import MasterAudio
from bvr.decomposer.stereo_cues import stereo_pan_pair
from bvr.decomposer.stereo_recovery import _restore_turn_edges, recover_stereo_speakers
from bvr.decomposer.stereo_validation import _shared_residual, _simultaneous
from bvr.decomposer.types import _SpeechCandidate

RATE = 16000


def sources():
    """造两条频率和包络都不同、互不相关的立体声源信号喵。"""
    t = np.arange(3 * RATE) / RATE
    a = (
        0.12
        * np.sin(2 * np.pi * 230 * t + 3 * np.sin(15 * t))
        * (0.7 + 0.3 * np.cos(5 * t))
    )
    b = (
        0.14
        * np.sin(2 * np.pi * 710 * t + 2 * np.cos(19 * t))
        * (0.6 + 0.4 * np.sin(6 * t))
    )
    return a.astype("float32"), b.astype("float32")


def layout(a, b, pa, pb, bed=0):
    """按给定声像系数把两个源摆成左右声道，外加可选底噪，用来造测试用的立体声母带喵。"""
    return MasterAudio(
        np.column_stack(
            ((1 + pa) * a + (1 + pb) * b + bed, (1 - pa) * a + (1 - pb) * b + bed)
        ).astype("float32"),
        RATE,
    )


def identify(audio, rate):
    """取 180~300 Hz 和 650~770 Hz 两个频带的峰值并归一化，当作每个源的声纹替身。"""
    spectrum = abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1 / rate)
    bands = np.asarray(
        [
            spectrum[(freqs > lo) & (freqs < hi)].max()
            for lo, hi in [(180, 300), (650, 770)]
        ]
    )
    return bands / max(np.linalg.norm(bands), 1e-12)


def candidate(audio, origin="old"):
    """把一个波形包成带单段 clip、声纹向量和来源标签的候选语音片段喵。"""
    return _SpeechCandidate(
        audio, ((0, len(audio) / RATE, 1.0),), identify(audio, RATE), 1.0, (origin,)
    )


def engine():
    """拼一个够用的假引擎：语义模型恒判语音、嵌入器用频带识别、候选工厂指向本文件。"""
    return SimpleNamespace(
        config=DecompositionConfig(),
        sample_rate=RATE,
        _engine_config=SimpleNamespace(match_threshold=0.52),
        _music_first_state=None,
        _semantic=SimpleNamespace(
            assess=lambda *_: SimpleNamespace(
                speech_probability=0.99, interference_probability=0.02
            )
        ),
        _embedder=SimpleNamespace(embed=identify),
        _analyze_candidate=candidate,
        _assign_known_identities=lambda _: None,
    )


@pytest.mark.parametrize("channels_swapped", [False, True])
def test_unmix_recovers_two_overlapping_waveforms_and_keeps_old_track_identity(
    channels_swapped,
):
    """左右声道甚至整体交换后，都能解混回两条重叠波形并保留旧轨道的身份喵。"""
    a, b = sources()
    master = layout(a, b, -0.65, 0.5)
    if channels_swapped:
        master = MasterAudio(
            resample_poly(master.samples[:, ::-1], 3, 1, axis=0), 48000
        )
    # 原轨道里主要是 B，要保住它原来的输出槽位不动喵。
    result = recover_stereo_speakers(
        engine(), master, a + b, 1.0, [candidate(b + 0.1 * a)]
    )
    assert result is not None and len(result) == 2
    for got, ref in zip(result, (b, a), strict=True):
        # 掐头去尾比对中段，避开边界处滤波和重采样的瞬态差异。
        center = slice(RATE // 4, -RATE // 4)
        assert np.linalg.norm((got.audio - ref)[center]) < 0.01 * np.linalg.norm(
            ref[center]
        )


@pytest.mark.parametrize(
    "mode",
    [
        "mono",
        "coincident",
        "close",
        "third-pan",
        "one-identity",
        "one-speaker-limit",
        "fixed-one",
        "explicit-three",
        "semantic-music",
        "established-music-route",
        "foreign-old-track",
        "known-id-lost",
    ],
)
def test_rejects_unsupported_stereo_replacement(mode):
    """十二种不该替换立体声轨的情形都要老老实实返回 None，杂鱼主人别想蒙混过关喵。"""
    eng = engine()
    a, b = sources()
    mid = a + b
    master = layout(a, b, 0.7, -0.6)
    old = candidate(a)
    if mode == "mono":
        master = MasterAudio(mid[:, None], RATE)
    elif mode == "coincident":
        master = layout(a, b, 0.55, 0.55)
    elif mode == "close":
        master = layout(a, b, 0.5, 0.55)
    elif mode == "third-pan":
        # 再加第三个声像位置，三路声像解不唯一，必须拒绝。
        bed = 0.045 * np.sin(np.arange(len(a)) * 2 * np.pi * 1400 / RATE)
        master = layout(a, b, 0.7, -0.6, bed)
        mid = mid + bed
        assert stereo_pan_pair(master) is None
    elif mode == "one-identity":
        # 嵌入器只吐出一个方向，说明辨不出两个不同源。
        eng._embedder.embed = lambda *_: np.array([1.0, 0.0])
    elif mode == "one-speaker-limit":
        eng.config = replace(eng.config, max_speakers=1)
    elif mode == "fixed-one":
        eng.config = replace(eng.config, num_speakers=1)
    elif mode == "explicit-three":
        eng.config = replace(eng.config, num_speakers=3)
    elif mode == "semantic-music":
        eng._semantic.assess = lambda *_: SimpleNamespace(
            speech_probability=0.76, interference_probability=0.89
        )
    elif mode == "established-music-route":
        eng._music_first_state = object()
    elif mode == "foreign-old-track":
        old = candidate(np.random.default_rng(51).normal(size=len(a)).astype("float32"))
    else:
        old.speaker_id = "registered"
    assert recover_stereo_speakers(eng, master, mid, 1.0, [old]) is None


def test_panned_alternation_and_shared_background_are_not_evidence_of_two_voices():
    """左右交替说话和共同的底噪都不算两个人同时发声的证据，哼。"""
    a, b = sources()
    first = a.copy()
    second = b.copy()
    first[RATE:] = 0
    second[:RATE] = 0
    assert not _simultaneous(first, second, RATE)
    bed = 0.03 * np.sin(np.arange(len(a)) * 2 * np.pi * 1320 / RATE)
    assert _shared_residual(
        [candidate(a), candidate(b)],
        [candidate(a + 0.4 * bed), candidate(b + 0.6 * bed)],
        RATE,
    )


def test_restores_cut_onset_without_adding_isolated_sound():
    """被剪掉的起音要补回来，但孤零零的弱音不能顺手加进去喵。"""
    a, _ = sources()
    a[: RATE // 2] = 0
    a[2 * RATE :] = 0
    a[: RATE // 10] = 0.05
    before = replace(candidate(a), clips=((0.75, 1.8, 0.95),))
    after = _restore_turn_edges(before, a, RATE, 10)
    assert len(after.clips) == 1
    assert 0.4 < after.clips[0][0] < 0.55 and 1.95 < after.clips[0][1] < 2.1
    assert np.max(abs(after.audio[: RATE // 5])) == 0


def test_a_short_edit_cannot_swap_an_established_track():
    """一小段波形互换不能把已经稳定的轨道身份调包喵。"""
    from bvr.decomposer.stereo_validation import _guide_order

    a, b = (np.tile(x, 3) for x in sources())
    lo, hi = round(2.24 * RATE), round(2.56 * RATE)
    new_a, new_b = a.copy(), b.copy()
    # 只在 2.24~2.56 秒之间把两条轨道的波形对调，其余时间保持不变。
    new_a[lo:hi], new_b[lo:hi] = b[lo:hi], a[lo:hi]
    guides = [candidate(a), candidate(b)]
    assert _guide_order(guides, [candidate(new_a), candidate(new_b)], RATE) is None
