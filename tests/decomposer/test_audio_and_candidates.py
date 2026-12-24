"""音频预处理、重复检测和候选筛选的回归测试，归一化、淡入淡出、分窗收尾都归这管喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.audio import MasterAudio
from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.audio_ops import (
    _fade_regions,
    _frame_activity_intervals,
    _normalized_with_gain,
    _resample_to_master,
)
from bvr.decomposer.types import _ConventionalState, _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment


def test_normalization_gain_restores_original_scale() -> None:
    """验证归一化记录的 gain 能把音频还原回原始量级（均值已去掉）。"""
    original = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.02
    scaled, gain = _normalized_with_gain(original)
    assert gain > 1.0
    assert float(np.sqrt(np.mean(scaled**2))) > float(np.sqrt(np.mean(original**2)))
    np.testing.assert_allclose(scaled / gain, original - original.mean(), atol=1e-5)


def test_region_mask_zeros_outside_and_applies_fade() -> None:
    """验证区间掩码把区间外清零，并在区间边缘施加淡入淡出。"""
    samples = np.ones(16000, dtype=np.float32)
    # 只保留 0.25~0.75 秒，即第 4000~12000 个采样点
    result = _fade_regions(samples, 16000, [(0.25, 0.75)], fade_ms=10)
    assert np.all(result[:4000] == 0)
    assert np.all(result[12000:] == 0)
    assert result[8000] == 1.0
    assert result[4000] == 0.0
    assert 0.0 < result[4001] < result[4080] < 1.0


def test_resample_to_master_aligns_exact_length() -> None:
    """验证重采样到 master 后长度和 dtype 精确对齐。"""
    master = MasterAudio(
        samples=np.zeros((44100 * 2, 2), dtype=np.float32),
        sample_rate=44100,
    )
    aligned = _resample_to_master(np.ones(16000, dtype=np.float32), 16000, master)
    assert aligned.shape == (88200,)
    assert aligned.dtype == np.float32


def test_frame_activity_keeps_continuous_quiet_speech_and_merges_turn_gaps() -> None:
    """验证连续的低音量语音不会被切碎，而短停顿会被合并成一个区间。"""
    sample_rate = 16000
    # 底噪 0.003 叠加 0.02 幅度的正弦，整体仍然很轻
    quiet = (
        np.full(sample_rate * 3, 0.003, dtype=np.float32)
        + np.sin(np.linspace(0.0, 200.0, sample_rate * 3)).astype(np.float32) * 0.02
    )
    quiet_intervals = _frame_activity_intervals(
        quiet,
        sample_rate,
        absolute_floor_dbfs=None,
    )

    sparse = np.zeros(sample_rate * 5, dtype=np.float32)
    # 两段 1 秒语音，中间隔 0.5 秒静音，超过 merge_gap 不该被合并
    sparse[int(0.5 * sample_rate) : int(1.5 * sample_rate)] = quiet[:sample_rate]
    sparse[int(2.0 * sample_rate) : int(3.0 * sample_rate)] = quiet[:sample_rate]
    sparse_intervals = _frame_activity_intervals(
        sparse,
        sample_rate,
        absolute_floor_dbfs=None,
        merge_gap_seconds=0.20,
    )
    # 孤零零的 0.25 秒语音，前后都是长静音，只应该留下它自己
    very_sparse = np.zeros(sample_rate * 8, dtype=np.float32)
    very_sparse[4 * sample_rate : round(4.25 * sample_rate)] = quiet[
        : round(0.25 * sample_rate)
    ]
    very_sparse_intervals = _frame_activity_intervals(
        very_sparse,
        sample_rate,
        absolute_floor_dbfs=None,
        merge_gap_seconds=0.20,
    )

    assert len(quiet_intervals) == 1
    assert quiet_intervals[0] == pytest.approx((0.0, 3.0), abs=0.11)
    assert len(sparse_intervals) == 2
    assert sparse_intervals[0] == pytest.approx((0.5, 1.5), abs=0.11)
    assert sparse_intervals[1] == pytest.approx((2.0, 3.0), abs=0.11)
    assert len(very_sparse_intervals) == 1
    assert very_sparse_intervals[0] == pytest.approx((4.0, 4.25), abs=0.11)


def test_frame_activity_does_not_expand_boundary_impulse() -> None:
    """验证开头的单个脉冲只占一帧，不会被扩展；带 dBFS 门限时直接被滤掉。"""
    sample_rate = 16000
    impulse = np.zeros(sample_rate * 3, dtype=np.float32)
    # 只有第 0 个采样点是 1.0，其余全静音
    impulse[0] = 1.0

    intervals = _frame_activity_intervals(
        impulse,
        sample_rate,
        absolute_floor_dbfs=None,
    )
    floored = _frame_activity_intervals(
        impulse,
        sample_rate,
        absolute_floor_dbfs=-10.0,
    )

    assert intervals == ((0.0, 0.1),)
    assert floored == ()


def test_duplicate_detection_prefers_aligned_waveform_over_blended_embedding() -> None:
    """验证重复检测优先看对齐后的波形；embedding 混了别的声音也不影响判断。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    # 波形相同、embedding 正交：应该判为重复
    first = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32),
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    same_wave = type(
        "CandidateLike",
        (),
        {
            "audio": np.ones(16000, dtype=np.float32) * 0.5,
            "embedding": np.array([0.0, 1.0], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    # 前半正、后半反相：embedding 相似但波形对不上，不该判重
    different = type(
        "CandidateLike",
        (),
        {
            "audio": np.concatenate(
                [np.ones(8000, dtype=np.float32), -np.ones(8000, dtype=np.float32)]
            ),
            "embedding": np.array([0.85, 0.52], dtype=np.float32),
            "cluster_id": None,
            "origins": (),
        },
    )()
    assert engine._duplicate_index(same_wave, [first]) == 0
    assert engine._duplicate_index(different, [first]) is None


def test_duplicate_detection_does_not_waveform_merge_distinct_anonymous_clusters() -> (
    None
):
    """验证不同 cluster 的匿名候选即使波形一致，也不会被合并。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    first = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
        cluster_id=0,
    )
    different_cluster = _SpeechCandidate(
        audio=np.ones(16000, dtype=np.float32),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.array([0.85, 0.5268], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:1+voxlock",),
        cluster_id=1,
    )

    assert engine._duplicate_index(different_cluster, [first]) is None


def test_final_candidate_selection_uses_count_hint_but_keeps_strong_blind_pair() -> (
    None
):
    """验证收尾筛选参考人数提示裁剪碎片，但强盲分离出的两条会保留。"""
    def candidate(duration: float) -> _SpeechCandidate:
        """按给定时长构造一条盲分离候选，音频本身不参与这里的选择。"""
        return _SpeechCandidate(
            audio=np.zeros(1, dtype=np.float32),
            clips=((0.0, duration, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=("voxlock:blind_peel",),
        )

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)

    # 提示 2 人时，0.79 秒的碎片被裁掉，保留 5.2 和 0.96
    pruned = engine._select_final_candidates(
        [candidate(0.79), candidate(5.2), candidate(0.96)], 2
    )
    # 提示只要 1 人，但两条都够长，强盲对不该被强行拆散
    strong_pair = engine._select_final_candidates([candidate(6.8), candidate(5.3)], 1)
    weak_fragment = engine._select_final_candidates([candidate(9.8), candidate(2.3)], 1)
    # 显式指定 num_speakers=1 时严格只留最长的一条
    engine.config = DecompositionConfig(num_speakers=1, max_speakers=4)
    explicit_one = engine._select_final_candidates([candidate(6.8), candidate(5.3)], 1)
    engine.config = DecompositionConfig(max_speakers=4)
    # 实际 4 条但提示只有 2 人，不能真的裁到 2 条，最长 3 条应保留
    undercounted = engine._select_final_candidates(
        [candidate(5.2), candidate(4.1), candidate(2.2), candidate(0.7)], 2
    )
    empty = engine._select_final_candidates([], 2)

    assert [item.duration for item in pruned] == [5.2, 0.96]
    assert [item.duration for item in strong_pair] == [6.8, 5.3]
    assert [item.duration for item in weak_fragment] == [9.8]
    assert [item.duration for item in explicit_one] == [6.8]
    assert [item.duration for item in undercounted] == [5.2, 4.1, 2.2]
    assert empty == []


def _windowed_state(
    mixture: np.ndarray,
    candidates: list[_SpeechCandidate],
    *,
    estimated_target: int,
) -> _ConventionalState:
    """构造一个分窗分离模式下的 `_ConventionalState`，其余字段用默认空值。"""
    return _ConventionalState(
        mixture_scaled=mixture,
        # residual 从完整 mixture 开始，后续由收尾逻辑扣掉已确认的候选
        residual=mixture.copy(),
        candidates=candidates,
        warnings=[],
        diarization=None,
        estimated_target=estimated_target,
        target_count=estimated_target,
        reference_diarization=None,
        prototypes={},
        diarization_cluster_ids=set(),
        next_cluster_id=len(candidates),
        covered_clusters=set(),
        mismatch_rejections=0,
        crosstalk_fallbacks=0,
        frontend_candidates=[],
        allow_voxlock_residual=False,
        prefer_diarization_extraction=False,
        using_windowed_separation=True,
    )


def test_windowed_finalization_uses_clean_anchor_and_keeps_short_independent_track() -> (
    None
):
    """验证分窗收尾会用干净的 gating anchor，并保留被裁短但独立的短 track。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    engine._extractor = object()
    engine._gallery = None
    duration = 7.0
    time = np.arange(round(duration * 16000), dtype=np.float64) / 16000.0
    first_audio = (0.05 * np.sin(2.0 * np.pi * 220.0 * time)).astype(np.float32)
    second_audio = (0.03 * np.sin(2.0 * np.pi * 440.0 * time)).astype(np.float32)
    mixture = first_audio + second_audio

    def candidate(
        index: int,
        track_duration: float,
        audio: np.ndarray,
    ) -> _SpeechCandidate:
        """按给定 track 时长截断音频，构造带 window 证据的分窗候选。"""
        masked = audio.copy()
        # 超过 track 时长的部分直接清零
        masked[round(track_duration * 16000) :] = 0.0
        return _SpeechCandidate(
            audio=masked,
            clips=((0.0, track_duration, 0.9),),
            embedding=np.eye(2, dtype=np.float32)[index],
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_evidence=0.6 + 0.4 * index,
            window_support=2,
            cluster_silhouette=0.4,
            window_diagnostics=("windowed_short_clusters_dropped:1",),
        )

    state = _windowed_state(
        mixture,
        [candidate(0, 6.0, first_audio), candidate(1, 5.0, second_audio)],
        estimated_target=1,
    )
    gate_calls: list[tuple[int | None, dict[str, float | None]]] = []

    def gate(
        proposal: _SpeechCandidate,
        target: np.ndarray,
        rivals: list[np.ndarray],
        **kwargs: float | None,
    ) -> _SpeechCandidate | None:
        """替身串扰门控：cluster 0 裁到 3 秒，cluster 1 保留 5 秒。"""
        gate_calls.append((proposal.cluster_id, kwargs))
        kept_duration = 3.0 if proposal.cluster_id == 0 else 5.0
        gated_audio = proposal.audio.copy()
        gated_audio[round(kept_duration * 16000) :] = 0.0
        return _SpeechCandidate(
            audio=gated_audio,
            clips=((0.0, kept_duration, 0.9),),
            embedding=target,
            confidence=0.9,
            origins=proposal.origins,
            cluster_id=proposal.cluster_id,
            crosstalk_gated_seconds=proposal.duration - kept_duration,
        )

    engine._build_window_gating_anchors = lambda items: [
        (item.embedding.copy(), True) for item in items
    ]
    engine._gate_candidate_regions = gate
    candidates, residual, warnings = engine._finalize_conventional_candidates(state)

    assert [call[0] for call in gate_calls] == [0, 1]
    assert all(call[1]["window_seconds"] == 1.0 for call in gate_calls)
    assert len(candidates) == 2
    assert sorted(candidate.duration for candidate in candidates) == pytest.approx(
        [3.0, 5.0]
    )
    np.testing.assert_allclose(
        residual,
        mixture - candidates[0].audio - candidates[1].audio,
        atol=1e-6,
    )
    assert "windowed_short_clusters_dropped:1" in warnings
    assert "windowed_clean_gating_anchors:2" in warnings
    assert "windowed_final_candidates_pruned" not in " ".join(warnings)
    assert "crosstalk_gate_fallbacks" not in " ".join(warnings)


def test_windowed_finalization_restores_unanchored_candidate_on_gate_failure() -> None:
    """验证门控返回 None 时，未被锚定的候选会原样恢复，并记下 fallback 警告。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    engine._extractor = object()
    engine._gallery = None
    duration = 7.0
    mixture = np.full(round(duration * 16000), 0.05, dtype=np.float32)

    def candidate(index: int, track_duration: float) -> _SpeechCandidate:
        """构造前 `track_duration` 秒有声音、其余静音的分窗候选。"""
        audio = np.zeros_like(mixture)
        audio[: round(track_duration * 16000)] = 0.05
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, track_duration, 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_support=2,
            cluster_silhouette=0.4,
        )

    state = _windowed_state(
        mixture,
        [candidate(0, 6.0), candidate(1, 5.0)],
        estimated_target=2,
    )

    def gate(
        proposal: _SpeechCandidate,
        target: np.ndarray,
        rivals: list[np.ndarray],
        **kwargs: float | None,
    ) -> _SpeechCandidate | None:
        """替身门控：cluster 0 直接失败返回 None，cluster 1 幅度减半。"""
        if proposal.cluster_id == 0:
            return None
        return _SpeechCandidate(
            audio=proposal.audio * 0.5,
            clips=((0.0, 5.0, 0.9),),
            embedding=target,
            confidence=0.9,
            origins=proposal.origins,
            cluster_id=proposal.cluster_id,
            crosstalk_gated_seconds=0.0,
        )

    engine._build_window_gating_anchors = lambda items: [
        (item.embedding.copy(), False) for item in items
    ]
    engine._gate_candidate_regions = gate

    candidates, _, warnings = engine._finalize_conventional_candidates(state)

    assert len(candidates) == 2
    assert candidates[0].audio[: 6 * 16000].max() == pytest.approx(0.05)
    assert candidates[1].audio.max() == pytest.approx(0.025)
    assert "crosstalk_gate_fallbacks:1" in warnings


def test_single_windowed_candidate_skips_crosstalk_gating() -> None:
    """验证只有一个分窗候选时完全跳过串扰门控，连锚点都不建。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    engine._extractor = object()
    engine._gallery = None
    mixture = np.full(16000, 0.05, dtype=np.float32)
    candidate = _SpeechCandidate(
        audio=mixture.copy(),
        clips=((0.0, 1.0, 0.9),),
        embedding=np.ones(2, dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        cluster_id=0,
    )
    state = _windowed_state(mixture, [candidate], estimated_target=1)

    def unexpected(*args, **kwargs):
        """门控相关方法一旦被调用就炸，证明单候选路径真的没走它们。"""
        raise AssertionError("single-speaker windowed candidates must not be gated")

    engine._build_window_gating_anchors = unexpected
    engine._gate_candidate_regions = unexpected
    candidates, _, warnings = engine._finalize_conventional_candidates(state)

    assert candidates == [candidate]
    assert "crosstalk_gate_fallbacks" not in " ".join(warnings)


def test_windowed_final_selection_drops_correlated_weak_extra() -> None:
    """验证收尾筛选会丢掉与主 track 高度相关、又很弱的额外候选。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    duration = 10.0
    time = np.arange(round(duration * 16000), dtype=np.float64) / 16000.0
    main_audio = (0.2 * np.cos(2.0 * np.pi * 220.0 * time)).astype(np.float32)
    # extra 只在 4~7 秒出现，且是主 track 的 0.8 倍复制品
    extra_audio = np.zeros_like(main_audio)
    extra_audio[4 * 16000 : 7 * 16000] = 0.8 * main_audio[4 * 16000 : 7 * 16000]
    main = _SpeechCandidate(
        audio=main_audio,
        clips=((0.0, duration, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=1.0,
        cluster_silhouette=0.5,
    )
    extra = _SpeechCandidate(
        audio=extra_audio,
        clips=((4.0, 7.0, 0.9),),
        embedding=np.array([0.99, 0.14], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=0.8,
        cluster_silhouette=0.03,
    )

    selected = engine._select_windowed_final_candidates([extra, main], 1)

    assert selected == [main]


def test_window_gating_anchor_falls_back_when_candidate_never_dominates() -> None:
    """验证候选从未在任何区间占主导时，锚点回退到自身 embedding 并标记非干净。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=4)
    engine.sample_rate = 16000
    time = np.arange(10 * 16000, dtype=np.float64) / 16000.0
    loud = _SpeechCandidate(
        audio=(0.2 * np.cos(2.0 * np.pi * 220.0 * time)).astype(np.float32),
        clips=((0.0, 10.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
    )
    quiet = _SpeechCandidate(
        audio=(0.05 * np.cos(2.0 * np.pi * 440.0 * time)).astype(np.float32),
        clips=((0.0, 10.0, 0.9),),
        embedding=np.array([0.0, 1.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
    )
    calls: list[tuple[tuple[float, float], ...]] = []

    def embed(audio: np.ndarray, intervals: tuple[tuple[float, float], ...]):
        """不管喂什么音频都返回 loud 的 embedding，模拟永远不占主导的情况。"""
        calls.append(intervals)
        return loud.embedding.copy()

    engine._embed_track = embed
    anchors = engine._build_window_gating_anchors([loud, quiet])

    assert [clean for _, clean in anchors] == [True, False]
    np.testing.assert_allclose(anchors[1][0], quiet.embedding)
    assert len(calls) == 1
    assert calls[0][0][0] == pytest.approx(0.0, abs=0.11)
    assert calls[0][-1][1] == pytest.approx(10.0, abs=0.11)


def test_blind_discovery_can_exceed_diarization_count_with_strong_tracks() -> None:
    """验证盲分离发现能突破 diarization 给出的人数，只要 track 足够强。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=4,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(
                DiarizationSegment(0.0, 5.0, 0),
                DiarizationSegment(5.0, 9.0, 1),
            ),
            num_speakers=2,
        )
    )
    engine._diarization_prototypes = lambda mixture, diarization: {
        0: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        1: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    call_count = 0
    # 四条盲分离 track 的时长，后两条是 diarization 没数出来的额外说话人
    durations = [5.0, 4.0, 2.5, 2.0]

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把每次提取结果包成一条正交 embedding 的候选。"""
        index = call_count - 1
        return _SpeechCandidate(
            audio=audio,
            clips=((float(index * 4), float(index * 4 + durations[index]), 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    def extract(samples: np.ndarray, reference=None):
        """每次调用递增计数，返回频率逐次升高的微弱正弦波。"""
        nonlocal call_count
        call_count += 1
        time = np.arange(len(samples), dtype=np.float32) / 16000.0
        frequency = 110.0 * call_count
        return (0.001 * np.sin(2.0 * np.pi * frequency * time)).astype(np.float32)

    engine._extractor = SimpleNamespace(extract=extract)
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = analyze
    engine._has_unresolved_speech = lambda residual: call_count < 4
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    mixture = np.full(32000, 0.05, dtype=np.float32)

    candidates, _, _ = engine._extract_speech_tracks(mixture)

    assert call_count == 4
    assert len(candidates) == 4
    assert {candidate.cluster_id for candidate in candidates} == {0, 1, 2, 3}


def test_blind_peeling_subtracts_accepted_audio_instead_of_full_proposal() -> None:
    """验证盲剥离只从 residual 里扣掉被接受的部分，而不是整段 proposal。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    checks = 0

    def unresolved(residual: np.ndarray) -> bool:
        """只在第一次检查时返回 True，让盲剥离循环多跑一轮。"""
        nonlocal checks
        checks += 1
        return checks == 1

    engine._has_unresolved_speech = unresolved
    proposed = np.full(16000, 0.2, dtype=np.float32)
    accepted = proposed.copy()
    accepted[:8000] = 0.0
    engine._extractor = SimpleNamespace(
        extract=lambda samples, reference=None: proposed
    )
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [])
    engine._analyze_candidate = lambda audio, origin: _SpeechCandidate(
        audio=accepted,
        clips=((0.5, 1.0, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=(origin,),
    )
    mixture = np.full(16000, 0.5, dtype=np.float32)

    candidates, residual, _ = engine._extract_speech_tracks(mixture)

    assert len(candidates) == 1
    # 前半段被拒了，这块区域必须留在 residual 里等下一次盲剥离
    assert np.allclose(residual[:8000], mixture[:8000])
    assert np.allclose(residual[8000:], mixture[8000:] - proposed[8000:])


def test_blind_peeling_falls_back_to_residual_vad_anchor() -> None:
    """验证盲剥离在没有参考时，会退回到 residual 上的 VAD anchor 再提取一次。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        max_speakers=2,
        enable_blind_speaker_discovery=True,
        enable_target_extraction=True,
    )
    engine.sample_rate = 16000
    engine._engine_config = EngineConfig(auto_download=False)
    engine._gallery = None
    engine._gallery_warning = ""
    engine._diarizer = None
    engine._has_unresolved_speech = lambda residual: True
    anchor = SimpleNamespace(start_sample=0, end_sample=16000)
    engine._segmenter = SimpleNamespace(segments=lambda audio, rate: [anchor])
    calls: list[np.ndarray | None] = []
    proposed = np.full(16000, 0.1, dtype=np.float32)

    def extract(samples: np.ndarray, reference=None):
        """记录传入的 reference，原样返回固定的 proposal。"""
        calls.append(None if reference is None else reference)
        return proposed

    def analyze(audio: np.ndarray, origin: str):
        """无 reference 的那次返回 None 表示失败，有 reference 时正常产出候选。"""
        if reference_is_none(calls):
            return None
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, 1.0, 0.9),),
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            confidence=0.9,
            origins=(origin,),
        )

    def reference_is_none(history: list[np.ndarray | None]) -> bool:
        """判断最近一次提取是否没有拿到 reference。"""
        return bool(history and history[-1] is None)

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = analyze

    candidates, _, _ = engine._extract_speech_tracks(
        np.full(16000, 0.3, dtype=np.float32)
    )

    assert len(calls) == 2
    assert calls[0] is None
    assert calls[1] is not None
    assert len(candidates) == 1
    assert candidates[0].origins == ("voxlock:residual_anchor",)
