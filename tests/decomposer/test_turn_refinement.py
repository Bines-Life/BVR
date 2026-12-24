"""反复出现的声纹拆分与二次细化测试喵，别把同一个人的话切成好几个人。"""

from types import SimpleNamespace

import numpy as np
import pytest

from bvr import Decomposer, DecompositionConfig, EngineConfig
from bvr.decomposer.turn_refinement import split_recurrent_voices
from bvr.decomposer.types import _SpeechCandidate


def _candidate(turns):
    """按 (起, 止, 频率) 造一条候选轨，默认五个 clip 覆盖 0~4、5~7、8~10、12~14、15~17 秒喵。"""
    rate = 16000
    audio = np.zeros(18 * rate, dtype=np.float32)
    for start, end, hz in turns:
        time = np.arange((end - start) * rate) / rate
        audio[start * rate : end * rate] = 0.15 * np.sin(2 * np.pi * hz * time)
    clips = [(0, 4), (5, 7), (8, 10), (12, 14), (15, 17)]
    return _SpeechCandidate(
        audio,
        tuple((s, e, 0.9) for s, e in clips),
        np.array([1, 0, 0], dtype=np.float32),
        0.9,
        ("diarization:0+voxlock",),
        cluster_id=0,
    )


def _tone_identity(audio, rate):
    """取 200/400/800 Hz 三个频点的幅值并归一化，当声纹识别替身喵。"""
    spectrum = abs(np.fft.rfft(audio))
    peaks = [spectrum[round(hz * len(audio) / rate)] for hz in (200, 400, 800)]
    return np.asarray(peaks) / np.linalg.norm(peaks)


def test_recurrent_identities_split_within_a_clip_and_preserve_audio():
    """同一条 clip 里来回出现的两个声纹要拆开，而且拆完各段音频必须原样保留喵。"""
    turns = [
        (0, 2, 200),
        (2, 4, 400),
        (5, 7, 200),
        (8, 10, 400),
        (12, 14, 200),
        (15, 17, 400),
    ]
    candidate = _candidate(turns)
    config = DecompositionConfig()
    children = split_recurrent_voices(
        candidate, [np.array([0, 0, 1])], _tone_identity, EngineConfig(), config
    )
    assert len(children) == 2
    # 两条子轨相加必须严格还原父轨，能量守恒一条都不能少喵。
    np.testing.assert_array_equal(
        children[0].audio + children[1].audio, candidate.audio
    )
    for start, end, hz in turns:
        # 直接比对源波形，包括第一条 clip 内部发生过切换的那一段喵。
        middle = slice(round((start + 0.25) * 16000), round((end - 0.25) * 16000))
        child = next(
            c for c in children if np.argmax(c.embedding) == (0 if hz == 200 else 1)
        )
        np.testing.assert_array_equal(child.audio[middle], candidate.audio[middle])


@pytest.mark.parametrize(
    ("frequencies", "rival"),
    [
        ([200, 200, 200, 200, 200], [0, 0, 1]),
        ([400, 200, 200, 200, 200], [0, 0, 1]),
        ([200, 400, 200, 400, 200], [0, 1, 0]),
    ],
    ids=["single", "one_turn", "already_on_another_track"],
)
def test_refinement_rejects_unsupported_extra_voice(frequencies, rival):
    """没有足够语音证据、只有一个话轮、或和已有轨道重复时，细化不能凭空多拆一条轨喵。"""
    clips = [(0, 4), (5, 7), (8, 10), (12, 14), (15, 17)]
    turns = [(s, e, hz) for (s, e), hz in zip(clips, frequencies, strict=True)]
    candidate = _candidate(turns)
    children = split_recurrent_voices(
        candidate,
        [np.array(rival)],
        _tone_identity,
        EngineConfig(),
        DecompositionConfig(),
    )
    assert children == [candidate]


@pytest.mark.parametrize(
    "config", [DecompositionConfig(num_speakers=2), DecompositionConfig(max_speakers=1)]
)
def test_refinement_respects_caller_count_limits(config):
    """细化阶段必须尊重调用方给定的人数上下限，不能自己加戏喵。"""
    engine = object.__new__(Decomposer)
    engine.config = config
    candidate = _candidate([(0, 4, 200)])
    state = SimpleNamespace(candidates=[candidate])
    engine._refine_diarization_tracks(state)
    assert state.candidates == [candidate]
