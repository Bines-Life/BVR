"""验证 music-first 路线里的辅助函数：stem 拟合、人声活动、turn 投影、区域分类和说话人分组喵。

这些函数都被上层直接调用，这里用人工构造的纯音和 soundscape 帧把边界情况钉死，
省得哪天改着改着把某个阈值或者顺序弄坏了还不自知。
"""

from __future__ import annotations

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer.music_first_activity import (
    _add_isolated_quiet_speech_activity,
    _classify_vocal_regions,
    _detect_vocal_activity,
    _fit_music_stems,
    _pad_classified_vocal_regions,
)
from bvr.decomposer.music_first_turns import (
    _mask_music_first_turn,
    _similarity_speaker_groups,
    _split_music_first_speech_regions,
)
from bvr.decomposer.types import _ClassifiedVocalRegion
from bvr.soundscape import SoundscapeFrame

from .helpers import (
    _ThreeBandEmbedder,
    _tone,
)


def test_fit_music_stems_recovers_coefficients_and_rejects_degenerate_stems() -> None:
    """能回归出 speech/music 的混合系数，并拒绝退化到全零的 stem。"""
    speech = _tone(330.0, 0.12, 2.0)
    music = _tone(180.0, 0.08, 2.0)
    # 混音是 0.8 倍 speech 加 0.6 倍 music，拟合应该精确还原这两个系数。
    mixture = 0.8 * speech + 0.6 * music

    fitted = _fit_music_stems(mixture, speech, music)

    assert fitted is not None
    vocal_fit, accompaniment_fit, error = fitted
    np.testing.assert_allclose(vocal_fit, 0.8 * speech, atol=2e-6)
    np.testing.assert_allclose(accompaniment_fit, 0.6 * music, atol=2e-6)
    assert error < 1e-5
    # vocal stem 全零时回归矩阵退化，只配返回 None。
    assert _fit_music_stems(mixture, np.zeros_like(speech), music) is None


def test_vocal_activity_detector_keeps_close_speaker_turns_separate() -> None:
    """VAD 要把时间上挨得很近的三段说话 turn 各自分开。"""
    sample_rate = 1000
    # 4 秒人声里放三段振幅 0.2 的 turn，伴奏恒定 0.1 用来测试抗干扰。
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    accompaniment = np.full(4 * sample_rate, 0.1, dtype=np.float32)
    for start, end in ((0.0, 0.8), (1.1, 1.9), (2.3, 3.0)):
        vocals[round(start * sample_rate) : round(end * sample_rate)] = 0.2

    intervals = _detect_vocal_activity(vocals, accompaniment, sample_rate)

    assert len(intervals) == 3
    assert intervals[0][0] == pytest.approx(0.0, abs=0.06)
    # 相邻 turn 的边界不许粘连，最后一段的尾端也不能拖过 3.11 秒。
    assert intervals[0][1] < intervals[1][0]
    assert intervals[1][1] < intervals[2][0]
    assert intervals[2][1] <= 3.11


def test_quiet_speech_activity_recovers_only_isolated_strong_speech() -> None:
    """轻声补漏只捞回离群且足够强的那一段 speech。"""
    sample_rate = 1000
    # 人声振幅 0.05、伴奏 0.03，两者很接近；三段分别落在不同的 soundscape 帧里。
    vocals = np.zeros(5 * sample_rate, dtype=np.float32)
    accompaniment = np.full(5 * sample_rate, 0.03, dtype=np.float32)
    for start, end in ((0.95, 1.10), (2.0, 2.25), (2.8, 2.95)):
        vocals[round(start * sample_rate) : round(end * sample_rate)] = 0.05
    # 第 1 帧 0~2.5 秒 speech_probability 高达 0.95，后两帧分别降到 0.10 和 0.02。
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=2.5,
            family="music",
            confidence=0.9,
            speech_probability=0.95,
            events=(("Speech", 0.95), ("Music", 0.9)),
            scores=(("music", 0.9), ("singing", 0.01)),
        ),
        SoundscapeFrame(
            start=2.5,
            end=3.5,
            family="music",
            confidence=0.9,
            speech_probability=0.10,
            events=(("Music", 0.9),),
            scores=(("music", 0.9), ("singing", 0.05)),
        ),
        SoundscapeFrame(
            start=3.5,
            end=5.0,
            family="music",
            confidence=0.9,
            speech_probability=0.02,
            events=(("Music", 0.9),),
            scores=(("music", 0.9), ("singing", 0.05)),
        ),
    ]

    activity = _add_isolated_quiet_speech_activity(
        [(0.0, 0.9), (4.0, 5.0)],
        vocals,
        accompaniment,
        frames,
        sample_rate,
    )

    # 2.0~2.25 这一段在 speech_probability 高的帧里且足够孤立，应当补回来。
    assert any(start <= 2.0 and end >= 2.2 for start, end in activity)
    # 0.95~1.10 紧贴已有的 (0.0, 0.9) 不算孤立，2.8~2.95 所在帧 speech_probability 太低，都不补。
    assert not any(start < 1.15 and end > 0.9 for start, end in activity)
    assert not any(start < 3.0 and end > 2.75 for start, end in activity)


def test_music_first_turn_projection_removes_correlated_accompaniment() -> None:
    """turn 投影要把 vocal stem 里和伴奏相关的成分扣掉。"""
    speech = _tone(330.0, 0.12, 2.0)
    music = _tone(180.0, 0.08, 2.0)
    # vocal stem 里混进了 0.1 倍的 music，投影系数该接近 0.1。
    vocal_stem = speech + 0.1 * music

    masked, clean_slice, projection = _mask_music_first_turn(
        vocal_stem,
        music,
        16000,
        active_start=0.2,
        active_end=1.8,
        start=0.1,
        end=1.9,
        fade_ms=5.0,
    )

    assert projection == pytest.approx(0.1, abs=2e-3)
    # 活跃区间 0.2~1.8 秒里，扣除后的波形和 music 应当几乎正交。
    active_music = music[round(0.2 * 16000) : round(1.8 * 16000)]
    active_clean = masked[round(0.2 * 16000) : round(1.8 * 16000)]
    numerator = float(np.dot(active_clean.astype(np.float64), active_music))
    denominator = float(np.linalg.norm(active_clean) * np.linalg.norm(active_music))
    assert abs(numerator / denominator) < 1e-4
    # clean_slice 的长度等于 end - start 对应的采样数。
    assert clean_slice.shape == (round((1.9 - 0.1) * 16000),)


def test_music_first_split_recovers_speaker_change_at_energy_valley() -> None:
    """music-first 切分要能在能量谷底认出说话人换了。"""
    sample_rate = 16000
    # 前 2 秒是 220 Hz 的 A，2.15 秒之后换成 440 Hz 的 B，中间 0.15 秒空隙就是能量谷底。
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    vocals[: 2 * sample_rate] = _tone(220.0, 0.15, 2.0)
    vocals[round(2.15 * sample_rate) :] = _tone(440.0, 0.15, 1.85)
    accompaniment = _tone(110.0, 0.04, 4.0)
    # 整段 0~4 秒先标成一个 speech 区域，期望在 2.075 秒附近切成两段。
    region = _ClassifiedVocalRegion(
        start=0.0,
        end=4.0,
        kind="speech",
        confidence=0.95,
        speech_probability=0.95,
        music_probability=0.9,
        singing_probability=0.01,
    )

    split = _split_music_first_speech_regions(
        [(region, 0.0, 4.0)],
        vocals,
        accompaniment,
        _ThreeBandEmbedder(),
        # 固定 1 秒 embedding 窗、0.5 秒 hop，并关掉全上下文 embedding 让结果可复现。
        EngineConfig(
            auto_download=False,
            enable_denoiser=False,
            embedding_window_seconds=1.0,
            embedding_hop_seconds=0.5,
            use_full_context_embedding=False,
        ),
        sample_rate,
        similarity_threshold=0.5,
    )

    assert len(split) == 2
    assert split[0][1] == pytest.approx(0.0)
    assert split[0][2] == pytest.approx(2.075, abs=0.11)
    # 两段首尾相接，既不重叠也不留缝，后一段到 4.0 秒结束。
    assert split[1][1] == pytest.approx(split[0][2])
    assert split[1][2] == pytest.approx(4.0)


def test_music_first_split_keeps_same_speaker_pause_together() -> None:
    """同一个说话人中间只是停顿了一下，切分不能把两段拆开。"""
    sample_rate = 16000
    # 两段都是 220 Hz，只是中间空了 0.15 秒，属于同一个人的停顿。
    vocals = np.zeros(4 * sample_rate, dtype=np.float32)
    vocals[: 2 * sample_rate] = _tone(220.0, 0.15, 2.0)
    vocals[round(2.15 * sample_rate) :] = _tone(220.0, 0.15, 1.85)
    accompaniment = _tone(110.0, 0.04, 4.0)
    region = _ClassifiedVocalRegion(
        start=0.0,
        end=4.0,
        kind="speech",
        confidence=0.95,
        speech_probability=0.95,
        music_probability=0.9,
        singing_probability=0.01,
    )

    split = _split_music_first_speech_regions(
        [(region, 0.0, 4.0)],
        vocals,
        accompaniment,
        _ThreeBandEmbedder(),
        EngineConfig(
            auto_download=False,
            enable_denoiser=False,
            embedding_window_seconds=1.0,
            embedding_hop_seconds=0.5,
            use_full_context_embedding=False,
        ),
        sample_rate,
        similarity_threshold=0.5,
    )

    # 音色一致，保持一整段 (0.0, 4.0)。
    assert len(split) == 1
    assert split[0][1:] == (0.0, 4.0)


def test_vocal_region_classification_and_midpoint_padding_prevent_overlap() -> None:
    """区域分类要分清 speech 和 vocal_music，中点 padding 不能让相邻区间叠在一起。"""
    # 0~1 秒帧 speech 0.9，属于纯 speech；1~2 秒帧 speech 只有 0.05、singing 0.8，属于 vocal_music。
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=1.0,
            family="music",
            confidence=0.9,
            speech_probability=0.9,
            events=(("Speech", 0.9),),
            scores=(("music", 0.9), ("singing", 0.01)),
        ),
        SoundscapeFrame(
            start=1.0,
            end=2.0,
            family="music",
            confidence=0.95,
            speech_probability=0.05,
            events=(("Music", 0.95),),
            scores=(("music", 0.95), ("singing", 0.8)),
        ),
    ]

    classified = _classify_vocal_regions(
        [(0.0, 1.0), (1.2, 2.0)],
        frames,
        speech_threshold=0.5,
        event_threshold=0.35,
    )
    # 各往外留 0.25 秒 padding 会撞上，于是在原边界 1.0 和 1.2 的中点 1.1 秒处切开。
    padded = _pad_classified_vocal_regions(classified, padding=0.25, duration=3.0)

    assert [region.kind for region in classified] == ["speech", "vocal_music"]
    assert padded[0][2] == pytest.approx(padded[1][1])
    assert padded[0][1] == pytest.approx(0.0)
    assert padded[1][2] == pytest.approx(2.25)


def test_dialogue_over_music_stays_speech_when_singing_evidence_is_low() -> None:
    """唱歌证据很低时，盖在音乐上的对白仍应判成 speech。"""
    # 两帧都 music≈0.98、speech≈0.95，但 singing 只有 0.004 和 0.008，明显是在说话不是唱歌。
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=1.0,
            family="music",
            confidence=0.98,
            speech_probability=0.96,
            events=(("Speech", 0.96), ("Music", 0.98)),
            scores=(("music", 0.98), ("singing", 0.004)),
        ),
        SoundscapeFrame(
            start=1.0,
            end=2.0,
            family="music",
            confidence=0.99,
            speech_probability=0.94,
            events=(("Music", 0.99), ("Speech", 0.94)),
            scores=(("music", 0.99), ("singing", 0.008)),
        ),
    ]

    classified = _classify_vocal_regions(
        [(0.0, 2.0)],
        frames,
        speech_threshold=0.5,
        event_threshold=0.35,
    )

    assert len(classified) == 1
    assert classified[0].kind == "speech"
    # 音乐概率照样保留，唱的概率维持在一个很低的水平。
    assert classified[0].music_probability > 0.98
    assert classified[0].singing_probability < 0.01


def test_similarity_speaker_groups_merge_same_voice_without_fabricating_count() -> None:
    """相似度分组要把同一个声音并到一起，又不能凭空凑出说话人数。"""
    # a、b 各有两段相近的向量；prompt 单独占最后一个轴，和谁都不像。
    first_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    second_a = np.array([0.6, 0.8, 0.0, 0.0, 0.0], dtype=np.float32)
    first_b = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    second_b = np.array([0.0, 0.0, 0.62, 0.785, 0.0], dtype=np.float32)
    prompt = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    embeddings = [first_a, first_b, second_a, second_b, prompt]
    weights = [1.0, 0.7, 0.9, 0.8, 0.6]

    # target_speakers=0 表示不指定人数、只按阈值分；=1 时归成 1 组；=5 偏大也不许硬拆。
    groups = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=0,
    )
    capped = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=1,
    )
    generous_target = _similarity_speaker_groups(
        embeddings,
        weights,
        similarity_threshold=0.55,
        max_speakers=8,
        target_speakers=5,
    )

    # a 两段归到 [0, 2]，b 两段归到 [1, 3]，prompt 自成一类 [4]。
    assert groups == [[0, 2], [1, 3], [4]]
    assert len(capped) == 1
    assert generous_target == groups
