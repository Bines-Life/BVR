"""验证 music-first 路由的端到端行为：turn 分组、重建守恒、background 复用和失败回退喵。

用假的分离器、声纹 embedder 和 soundscape 帧拼出可控场景，
检查 `Decomposer._extract_speech_tracks` 和 `_background_tracks` 的对外表现。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.audio_ops import _fade_regions
from bvr.decomposer.types import _MusicFirstState
from bvr.errors import BvrError
from bvr.separation import DiarizationResult, DiarizationSegment
from bvr.soundscape import SoundscapeFrame
from bvr.timeline import TrackKind

from .helpers import (
    _music_frames,
    _ThreeBandEmbedder,
    _tone,
)


@pytest.mark.parametrize("events", [False, True])
def test_music_first_route_groups_alternating_turns_and_reconstructs_exactly(
    monkeypatch,
    events,
) -> None:
    """music-first 路由要把交错的 turn 分好组，重建误差接近零并且能量守恒。"""
    sample_rate = 16000
    duration = 8.0
    accompaniment = _tone(110.0, 0.06, duration)
    vocals = np.zeros(round(duration * sample_rate), dtype=np.float32)
    # 五段人声的频率依次是 220/440/220/550/660 Hz，其中 4.5~6.5 秒的 550 Hz 会被划进 vocal_music 区间。
    tone_specs = (
        (0.0, 1.1, 220.0),
        (1.5, 2.2, 440.0),
        (2.8, 3.7, 220.0),
        (4.5, 6.5, 550.0),
        (6.9, 7.5, 660.0),
    )
    for start, end, frequency in tone_specs:
        first = round(start * sample_rate)
        last = round(end * sample_rate)
        vocals[first:last] = _tone(frequency, 0.15, duration)[first:last]
    mixture = vocals + accompaniment

    class FakeMusic:
        """假伴奏分离器：返回带 0.1 倍伴奏泄漏的 vocal stem 和一份干净的伴奏。"""

        calls = 0

        def separate(self, samples, rate):
            """记一次调用，固定返回人声 stem 和伴奏副本。"""
            self.calls += 1
            return vocals + 0.1 * accompaniment, accompaniment.copy()

    frames = _music_frames(duration)
    monkeypatch.setattr(
        "bvr.soundscape.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: frames,
    )
    # 绕过 `__init__` 手工拼一个 Decomposer，只注入本测试关心的组件。
    engine = object.__new__(Decomposer)
    # 事件轨开关不应改变音乐优先路线中的对白分组和加性重建。
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=events,
        enable_diarization=False,
        enable_target_extraction=False,
        enable_blind_speaker_separation=False,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    engine.sample_rate = sample_rate
    # embedding 用 1 秒窗、0.5 秒 hop 并关掉全上下文 embedding；响度目标 -20 dBFS，峰值上限 -1 dBFS。
    engine._engine_config = EngineConfig(
        auto_download=False,
        enable_denoiser=False,
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
        target_rms_dbfs=-20.0,
        peak_ceiling_dbfs=-1.0,
    )
    engine._music = FakeMusic()
    engine._semantic = object()
    engine._embedder = _ThreeBandEmbedder()
    # 假 diarizer 返回一对互相重叠的段；raw_segments 才是原始段，后面还会换一组来逼出 overlap 分支。
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.2, 0),
                DiarizationSegment(1.0, 2.2, 1),
            ),
            num_speakers=2,
            raw_segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(1.2, 2.2, 1),
            ),
        )
    )
    engine._gallery = None
    engine._extractor = None

    candidates, residual, warnings = engine._extract_speech_tracks(mixture)

    assert warnings == []
    assert len(candidates) == 3
    # 三组候选分别有 2、1、1 个 clip。
    assert [len(candidate.clips) for candidate in candidates] == [2, 1, 1]
    # 所有最终 cluster 都过了同一个 profile 的阈值，但名字只能给分最高的那个认领者；
    # 剩下的匿名 stem 和 residual 保持原样。
    engine._identity_config = engine._engine_config
    engine._identity_embedder = engine._embedder
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k: [
            {
                "speaker_id": "alice",
                "display_name": "Alice",
                "threshold": None,
                "score": 0.95 if embedding.argmax() == 0 else 0.75,
            }
        ]
    )
    named, named_residual, named_warnings = engine._extract_speech_tracks(mixture)
    # 只有最强的那一组拿到 alice，另外两组保持匿名，并把歧义写进 warning。
    assert [c.speaker_id for c in named] == ["alice", None, None]
    assert "ambiguous_speaker_identities:2" in named_warnings
    for original, mapped in zip(candidates, named, strict=True):
        np.testing.assert_array_equal(original.audio, mapped.audio)
    np.testing.assert_array_equal(residual, named_residual)
    engine._gallery = None
    # 下面核对第一轮 music-first 结果：clip 边界、embedding 归属和伴奏残留比例。
    assert candidates[0].clips[0][0] == pytest.approx(0.0)
    assert candidates[0].clips[0][1] < 1.25
    assert candidates[1].clips[0][0] < 1.55
    assert candidates[0].clips[1][0] > candidates[0].clips[0][1]
    assert candidates[0].embedding.argmax() == 0
    assert candidates[1].embedding.argmax() == 1
    assert candidates[2].embedding.argmax() == 2
    assert engine._embedder.min_accompaniment_ratio < 0.01
    # 4.5~6.5 秒这段 vocal_music 的能量不能落进 speech 候选 0 里。
    assert (
        candidates[0].audio[round(4.5 * sample_rate) : round(6.5 * sample_rate)].max()
        == 0
    )
    state = engine._music_first_state
    assert state is not None
    assert state.route == "turn_grouping"
    assert len(state.vocal_music_intervals) == 1
    assert state.vocal_music_intervals[0][0] <= 4.51
    assert state.vocal_music_intervals[0][1] >= 6.49
    assert state.reconstruction_error < 1e-5
    # 把 speech 候选、vocal_music 和 residual 加起来，应当精确还原输入混音。
    rendered_speech = sum(
        (candidate.audio for candidate in candidates), np.zeros_like(mixture)
    )
    vocal_music = _fade_regions(
        state.vocals_scaled,
        sample_rate,
        state.vocal_music_intervals,
        fade_ms=5.0,
    )
    np.testing.assert_allclose(
        rendered_speech + vocal_music + residual, mixture, atol=3e-6
    )

    original_candidates = candidates
    # 把 raw_segments 换成更宽的一段，并把常规路径打桩成只返回 1 个候选，逼出带残余的 overlap 分支。
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 1.2, 0),
                DiarizationSegment(1.0, 2.2, 1),
            ),
            num_speakers=2,
            raw_segments=(
                DiarizationSegment(0.0, 1.0, 0),
                DiarizationSegment(0.2, 2.2, 1),
            ),
        )
    )
    engine._extract_conventional_speech_tracks = lambda samples: (
        [original_candidates[0]],
        samples.copy(),
        [],
    )
    partial_candidates, _, partial_warnings = engine._extract_speech_tracks(mixture)

    assert len(partial_candidates) == 1
    assert "possible_unresolved_speech_in_background" in partial_warnings
    partial_state = engine._music_first_state
    assert partial_state is not None
    assert partial_state.route == "overlap_separation"
    assert partial_state.unresolved_overlap is True
    assert partial_state.overlap_residual_ratio is not None
    assert partial_state.overlap_residual_ratio > 0.3

    # 声纹提取整个失败时，退回保守分组，并把 warning 和回退次数记录下来。
    class _FailingEmbedder:
        """一调用 `embed` 就抛 `BvrError` 的 embedder。"""

        def embed(self, samples, sample_rate):
            """固定抛错，模拟声纹模型不可用。"""
            raise BvrError("声纹提取失败")

    # 去掉 diarizer、只允许 1 个说话人，让 4 个 turn 全靠保守分组兜底。
    engine._diarizer = None
    engine._embedder = _FailingEmbedder()
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        max_speakers=1,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    failed_candidates, _, failed_warnings = engine._extract_speech_tracks(mixture)

    assert len(failed_candidates) == 1
    assert failed_warnings == ["speech_turn_embedding_unavailable:4"]
    assert "embedding_unavailable_conservative_group" in failed_candidates[0].origins
    failed_state = engine._music_first_state
    assert failed_state is not None
    assert failed_state.conservative_embedding_fallbacks == 4

    class _FailFirstEmbedder:
        """前两次 `embed` 故意失败、之后正常的 embedder，模拟部分 turn 拿不到声纹。"""

        def __init__(self) -> None:
            """包一个真实的 `_ThreeBandEmbedder`，并把调用计数清零。"""
            self.inner = _ThreeBandEmbedder()
            self.calls = 0

        def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
            """前两次抛错，从第三次开始委托给内部 embedder。"""
            self.calls += 1
            if self.calls <= 2:
                raise BvrError("首轮声纹提取失败")
            return self.inner.embed(samples, sample_rate)

    engine._embedder = _FailFirstEmbedder()
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        diarization_boundary_padding_seconds=0.1,
        min_speaker_track_seconds=0.3,
        fade_ms=5.0,
    )
    mixed_candidates, _, mixed_warnings = engine._extract_speech_tracks(mixture)

    # 只有 1 个 turn 没拿到声纹；fallback 候选要保住那两个 clip，并且 clips 按起点排序。
    assert mixed_warnings == ["speech_turn_embedding_unavailable:1"]
    assert len(mixed_candidates) == 3
    fallback = next(
        candidate
        for candidate in mixed_candidates
        if "embedding_unavailable_conservative_group" in candidate.origins
    )
    assert len(fallback.clips) == 2
    assert [clip[0] for clip in fallback.clips] == sorted(
        clip[0] for clip in fallback.clips
    )
    assert fallback.start == pytest.approx(0.0)

    # 两条路径都拿不到结果时，`_music_first_state` 必须保持为 None，不许残留上一轮的状态。
    engine._extract_music_first_speech_tracks = lambda samples: None
    engine._extract_conventional_speech_tracks = lambda samples: (
        [],
        samples.copy(),
        [],
    )
    engine._extract_speech_tracks(mixture)
    assert engine._music_first_state is None


def test_music_first_background_reuses_fitted_stems_and_keeps_singing_track(
    monkeypatch,
) -> None:
    """music-first 的 background 要复用已拟合的 stems，并保留 music.vocals 这条唱歌轨。"""
    sample_rate = 16000
    duration = 10.0
    # 伴奏 180 Hz、人声 330 Hz；整段只有一个 music 帧，speech_probability 只有 0.05。
    accompaniment = _tone(180.0, 0.06, duration)
    vocals = _tone(330.0, 0.01, duration)
    mixture = vocals + accompaniment
    frames = [
        SoundscapeFrame(
            start=0.0,
            end=duration,
            family="music",
            confidence=0.95,
            speech_probability=0.05,
            events=(("Music", 0.95),),
            scores=(("music", 0.95), ("singing", 0.01)),
        )
    ]
    monkeypatch.setattr(
        "bvr.soundscape.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: frames,
    )
    # 手工塞一个已算好的 `_MusicFirstState`：vocal_music 区间只有 1.0~1.1 秒，背景模型是 spleeter 和 audio-tagger。
    state = _MusicFirstState(
        vocals_scaled=vocals,
        accompaniment_scaled=accompaniment,
        vocal_music_intervals=((1.0, 1.1),),
        music_intervals=((0.0, duration),),
        unclassified_intervals=(),
        mixture_frames=tuple(frames),
        vocal_music_confidence=0.9,
        music_confidence=0.95,
        reconstruction_error=0.01,
        route="turn_grouping",
        speech_turns=0,
        background_models=("spleeter", "audio-tagger"),
    )
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=True,
        enable_event_tracks=True,
        event_window_seconds=1.0,
        event_hop_seconds=1.0,
        min_event_track_seconds=0.05,
        fade_ms=5.0,
    )
    engine.sample_rate = sample_rate
    engine._semantic = object()
    engine._extractor = None
    # 让 `_music.separate` 一旦被调用就抛断言错误，确保背景轨复用的是 state 里现成的 stems。
    engine._music = SimpleNamespace(
        separate=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("pending fitted stems must be reused")
        )
    )
    engine._music_first_state = state

    tracks, warnings = engine._background_tracks(
        accompaniment, mixture, gain=1.0, duration=duration
    )

    # 背景侧产出 background、music 和只覆盖 1.0~1.1 秒的 music.vocals 三条轨。
    by_id = {track.track_id: track for track in tracks}
    assert set(by_id) == {"background", "music", "music.vocals"}
    assert warnings == []
    assert by_id["music.vocals"].kind is TrackKind.MUSIC_VOCALS
    assert by_id["music.vocals"].clips[0].start_ms == 1000
    assert by_id["music.vocals"].clips[0].end_ms == 1100
    # 1.0 秒之前的波形基本为零；models 里 audio-tagger 排在 spleeter 前面，background 就是原伴奏。
    assert np.max(np.abs(by_id["music.vocals"].audio[: sample_rate - 10])) < 0.01
    assert by_id["music.vocals"].models == ("audio-tagger", "spleeter")
    np.testing.assert_allclose(by_id["background"].audio, accompaniment, atol=1e-7)

    # 背景帧显示 95% 概率是 speech 时，哪怕 family 写着 music，也得警告可能有未解决的 speech。
    monkeypatch.setattr(
        "bvr.soundscape.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: [
            SoundscapeFrame(
                start=0.0,
                end=duration,
                family="music",
                confidence=0.20,
                speech_probability=0.95,
                events=(("Speech", 0.95),),
                scores=(("music", 0.20), ("singing", 0.01)),
            )
        ],
    )
    _, speech_warnings = engine._background_tracks(
        accompaniment, mixture, gain=1.0, duration=duration
    )

    assert "possible_unresolved_speech_in_background" in speech_warnings

    # 只有前 2 秒是 speech 帧，但那段残余振幅被压到 0.002 倍，太安静就不该再报未解决 speech。
    monkeypatch.setattr(
        "bvr.soundscape.SoundscapeAnalyzer.frames",
        lambda self, samples, sample_rate: [
            SoundscapeFrame(
                start=0.0,
                end=2.0,
                family="music",
                confidence=0.20,
                speech_probability=0.95,
                events=(("Speech", 0.95),),
                scores=(("music", 0.20), ("singing", 0.01)),
            ),
            SoundscapeFrame(
                start=2.0,
                end=duration,
                family="music",
                confidence=0.95,
                speech_probability=0.05,
                events=(("Music", 0.95),),
                scores=(("music", 0.95), ("singing", 0.01)),
            ),
        ],
    )
    quiet_speech_residual = accompaniment.copy()
    quiet_speech_residual[: 2 * sample_rate] *= 0.002
    _, quiet_warnings = engine._background_tracks(
        quiet_speech_residual, mixture, gain=1.0, duration=duration
    )

    assert "possible_unresolved_speech_in_background" not in quiet_warnings
