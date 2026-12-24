"""窗口化 SepFormer 分离回归测试：跨块聚类拼接、极性对齐、裁剪与候选剪枝喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _SpeechCandidate

from .helpers import (
    _tone,
)


def test_windowed_sepformer_clusters_and_stitches_across_chunks() -> None:
    """分窗分离后要按说话人聚类并跨块拼接成完整轨道。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    # 三个不同频率的正弦音代表三个说话人，总长 17 秒
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    starts = (0, 6 * 16000, 9 * 16000)
    mixture = tones[0] + tones[1] + tones[2]
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """按调用次序把各说话人音频的对应片段挤出来，模拟窗口分离。"""
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """用三个频率的复投影幅度找出最匹配的说话人，并写成 one-hot embedding。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(
                np.dot(
                    audio,
                    np.exp(-2j * np.pi * frequency * time),
                )
            )
            for frequency in frequencies
        ]
        index = int(np.argmax(projections))
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(4, dtype=np.float32)[index],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    # 3 次窗口调用后应聚成 3 条轨道，总数覆盖全部时间且相互分离度很高
    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9
    assert all(
        candidate.origins == ("sepformer:windowed_3mix",) for candidate in candidates
    )
    assert all(candidate.clips == ((0.0, 17.0, 0.9),) for candidate in candidates)
    assigned = {int(np.argmax(candidate.embedding)) for candidate in candidates}
    assert assigned == {0, 1, 2}


def test_windowed_sepformer_aligns_stem_polarity_before_stitching() -> None:
    """拼接前要把各窗口 stem 的极性对齐，避免反相互相抵消。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    mixture = tones[0] + tones[1]
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """第三个窗口故意把第一条 stem 取反，考验极性对齐逻辑。"""
        nonlocal call
        start = starts[call]
        call += 1
        first = tones[0][start : start + len(segment)]
        if call == 3:
            first = -first
        return first, tones[1][start : start + len(segment)], np.zeros_like(segment)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """用复投影挑出 220/330Hz 中最像的说话人，并给 one-hot embedding。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(2, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 2
    for candidate in candidates:
        # 拼接后每条轨道都应有能量，且与其参考音正相关，说明反相被纠正了
        active = candidate.audio
        assert float(np.sqrt(np.mean(active**2))) > 0.04
        index = int(np.argmax(candidate.embedding))
        correlation = float(
            np.dot(
                active.astype(np.float64),
                tones[index].astype(np.float64),
            )
        )
        assert correlation > 0.0


def test_windowed_sepformer_replaces_redundant_tail_window() -> None:
    """尾部窗口过于冗余时，应被替换成更合适的位置而不是硬留。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 26.1) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        round(18.1 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """按第几次调用取对应起点，把各说话人片段依次送回。"""
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把最匹配的频率写成 one-hot embedding，并记录片段时长。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    # 允许 4 次窗口分离，但最终只保留 3 条轨道且分离度够高
    assert call == 4
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_redundant_tail_with_short_context() -> None:
    """上下文很短时，即使尾部窗口冗余也要保留，不能瞎删。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 14.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        round(6.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """按调用次序送出对应起点的各说话人片段。"""
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把最匹配的频率写成 one-hot embedding，并记录片段时长。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    # 总长只有 14.5 秒，3 次窗口调用后仍要保留 3 条轨道
    assert call == 3
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_keeps_distinct_tail_window() -> None:
    """尾部窗口内容确实有区分度时，要完整保留并跑满 5 次窗口。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    tones = [_tone(frequency, 1.0, 31.5) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = (
        0,
        6 * 16000,
        12 * 16000,
        18 * 16000,
        round(23.5 * 16000),
    )
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """按调用次序送出对应起点的各说话人片段。"""
        nonlocal call
        start = starts[call]
        call += 1
        return tuple(tone[start : start + len(segment)] for tone in tones)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把最匹配的频率写成 one-hot embedding，并记录片段时长。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze

    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert call == 5
    assert len(candidates) == 3
    assert silhouette > 0.9


def test_windowed_sepformer_trims_clips_to_actual_activity() -> None:
    """窗口拼接后的 clip 要裁剪到真正有声音的活动区间，不能虚报时长。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    # 第三个说话人只在 7～9 秒活跃，其余时间静音，用来检查 clip 裁剪
    full_tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    sparse_third = np.zeros_like(full_tones[2])
    sparse_third[7 * 16000 : 9 * 16000] = full_tones[2][7 * 16000 : 9 * 16000]
    stems = (full_tones[0], full_tones[1], sparse_third)
    mixture = full_tones[0] + full_tones[1] + sparse_third
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """按调用次序切出稀疏第三声道的对应片段，模拟窗口分离。"""
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return tuple(stem[start : start + len(segment)] for stem in stems)

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把一条波形按频率投影造出候选语音片段，作为聚类分析的输入喵。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze
    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 3
    sparse = next(
        candidate
        for candidate in candidates
        if int(np.argmax(candidate.embedding)) == 2
    )
    assert sparse.clips[0][0] == pytest.approx(7.0, abs=0.11)
    assert sparse.clips[0][1] == pytest.approx(9.0, abs=0.11)
    assert sparse.duration == pytest.approx(2.0, abs=0.22)
    assert np.max(np.abs(sparse.audio[: round(6.5 * 16000)])) == 0.0
    assert np.max(np.abs(sparse.audio[round(9.5 * 16000) :])) == 0.0
    assert all(
        float(np.sqrt(np.mean(candidate.audio**2))) > 0.01 for candidate in candidates
    )


def test_windowed_sepformer_preserves_continuous_quiet_cluster() -> None:
    """全程安静但连续存在的说话人聚类不能被当成噪声丢掉。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0, 440.0)
    duration = 60.0
    tones = [_tone(frequency, 1.0, duration) for frequency in frequencies]
    mixture = tones[0] + tones[1] + tones[2]
    starts = tuple(start * 16000 for start in (0, 6, 12, 18, 24, 30, 36, 42, 48, 52))
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """第三声道幅度压到 0.4 倍，用数值量级差异考验安静聚类的保留策略。"""
        nonlocal call
        start = starts[call]
        call += 1
        # SepFormer 声道的数值量级可能远大于归一化后的 mixture；连续但安静的
        # 说话人哪怕单窗口相对能量很低，也必须保留拼接资格，别乱扔喵。
        return (
            8.0 * tones[0][start : start + len(segment)],
            8.0 * tones[1][start : start + len(segment)],
            0.4 * tones[2][start : start + len(segment)],
        )

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """把一条波形按频率投影造出候选语音片段，作为聚类分析的输入喵。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(3, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze
    candidates, _ = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 3
    quiet = next(
        candidate
        for candidate in candidates
        if int(np.argmax(candidate.embedding)) == 2
    )
    assert quiet.window_evidence == pytest.approx(0.05, abs=0.005)
    assert quiet.duration == pytest.approx(duration, abs=0.2)
    assert all(not candidate.window_diagnostics for candidate in candidates)


def test_windowed_sepformer_drops_direction_redundant_cluster() -> None:
    """方向信息冗余的重复聚类要丢弃，并留下诊断标记。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    frequencies = (220.0, 330.0)
    tones = [_tone(frequency, 1.0, 17.0) for frequency in frequencies]
    mixture = tones[0] + tones[1]
    starts = (0, 6 * 16000, 9 * 16000)
    call = 0

    def separate(segment: np.ndarray) -> tuple[np.ndarray, ...]:
        """第三声道直接复制第一声道，制造方向冗余的重复聚类。"""
        nonlocal call
        start = starts[min(call, len(starts) - 1)]
        call += 1
        return (
            tones[0][start : start + len(segment)],
            tones[1][start : start + len(segment)],
            tones[0][start : start + len(segment)],
        )

    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=separate,
    )

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """用复投影挑出最像的 220/330Hz 说话人，并给 one-hot embedding。"""
        time = np.arange(len(audio), dtype=np.float64) / 16000.0
        projections = [
            abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time)))
            for frequency in frequencies
        ]
        return _SpeechCandidate(
            audio=np.asarray(audio, dtype=np.float32),
            clips=((0.0, len(audio) / 16000.0, 0.9),),
            embedding=np.eye(2, dtype=np.float32)[int(np.argmax(projections))],
            confidence=0.9,
            origins=(origin,),
        )

    engine._analyze_separated_stem = analyze
    candidates, silhouette = engine._separate_speakers_in_windows(mixture)

    assert len(candidates) == 2
    assert silhouette > 0.95
    assert all(
        "windowed_duplicate_clusters_dropped:1" in candidate.window_diagnostics
        for candidate in candidates
    )


def test_windowed_candidate_pruning_removes_mixed_residual_and_keeps_quiet_speaker() -> (
    None
):
    """候选剪枝要删掉混入残差的重复项，同时保住声音很小的安静说话人。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 10.0
    # main 是 10 秒 220Hz，中间的 4～7 秒混入了 330Hz 的 3 秒干扰
    main_audio = _tone(220.0, 0.2, duration)
    quiet_audio = _tone(440.0, 0.02, duration)
    mixed_audio = main_audio.copy()
    mixed_audio[4 * 16000 : 7 * 16000] += _tone(330.0, 0.2, 3.0)

    def candidate(
        index: int,
        clips: tuple[tuple[float, float, float], ...],
        embedding: list[float],
        evidence: float,
        silhouette: float,
        audio: np.ndarray,
    ) -> _SpeechCandidate:
        """组装带 window_evidence 与 silhouette 的候选，方便构造剪枝场景。"""
        return _SpeechCandidate(
            audio=audio,
            clips=clips,
            embedding=np.asarray(embedding, dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_evidence=evidence,
            window_support=4,
            cluster_silhouette=silhouette,
        )

    # 四个候选：主说话人、第二说话人、混合残差、以及极安静的第三说话人
    main = candidate(
        0,
        ((0.0, 10.0, 0.9),),
        [1.0, 0.0, 0.0],
        1.0,
        0.5,
        main_audio,
    )
    second = candidate(
        1,
        ((0.0, 4.0, 0.9),),
        [0.0, 1.0, 0.0],
        0.7,
        0.4,
        _tone(330.0, 0.2, 4.0),
    )
    mixed_residual = candidate(
        2,
        ((4.0, 7.0, 0.9),),
        [0.85, 0.527, 0.0],
        0.8,
        0.03,
        mixed_audio,
    )
    quiet_speaker = candidate(
        3,
        ((0.0, 10.0, 0.9),),
        [0.0, 0.0, 1.0],
        0.05,
        0.03,
        quiet_audio,
    )

    kept, counts = engine._prune_windowed_candidates(
        [quiet_speaker, mixed_residual, second, main]
    )

    # mixed_residual 的 embedding 是 main 与 second 的混合，应被当作冗余项剔除
    assert {int(np.argmax(item.embedding)) for item in kept} == {0, 1, 2}
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 0,
        "redundant_dropped": 1,
    }


def test_windowed_candidate_pruning_keeps_similar_orthogonal_speakers() -> None:
    """音色相似但来自不同正交方向的说话人不能被当成重复项删掉。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 10.0

    def candidate(
        index: int, frequency: float, embedding: list[float]
    ) -> _SpeechCandidate:
        """按给定频率和 embedding 造一个整段时长的候选，两个候选 embedding 很接近。"""
        audio = _tone(frequency, 0.2, duration)
        return _SpeechCandidate(
            audio=audio,
            clips=((0.0, duration, 0.9),),
            embedding=np.asarray(embedding, dtype=np.float32),
            confidence=0.9,
            origins=("sepformer:windowed_3mix",),
            cluster_id=index,
            window_evidence=1.0 if index == 0 else 0.2,
            window_support=4,
            cluster_silhouette=0.03,
        )

    first = candidate(0, 220.0, [0.95, 0.31, 0.0])
    second = candidate(1, 440.0, [0.94, 0.34, 0.0])

    kept, counts = engine._prune_windowed_candidates([first, second])

    assert kept == [first, second] or kept == [second, first]
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 0,
        "redundant_dropped": 0,
    }


def test_windowed_candidate_pruning_merges_complementary_same_speaker_views() -> None:
    """同一说话人的互补视图要合并成一个更完整的候选。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    duration = 6.0
    time = np.arange(round(duration * 16000), dtype=np.float64) / 16000.0
    # base 是全程 220Hz，extra 只在后半段叠加 440Hz，形成互补的两个视图
    base = (0.2 * np.sin(2.0 * np.pi * 220.0 * time)).astype(np.float32)
    extra = np.zeros_like(base)
    extra[3 * 16000 :] = (0.2 * np.sin(2.0 * np.pi * 440.0 * time[3 * 16000 :])).astype(
        np.float32
    )
    mixture = base + extra
    first = _SpeechCandidate(
        audio=base,
        clips=((0.0, duration, 0.9),),
        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        cluster_id=0,
        window_evidence=1.0,
        window_support=4,
        cluster_silhouette=0.4,
    )
    complementary = _SpeechCandidate(
        audio=mixture,
        clips=((0.0, duration, 0.9),),
        embedding=np.array([0.9, 0.4358899, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        cluster_id=1,
        window_evidence=0.4,
        window_support=4,
        cluster_silhouette=0.02,
    )

    # 合并后只留 cluster 0，时长保持完整，并且比原来的 base 更接近 mixture
    kept, counts = engine._prune_windowed_candidates(
        [complementary, first],
        mixture=mixture,
    )

    assert len(kept) == 1
    assert kept[0].cluster_id == 0
    assert kept[0].duration == pytest.approx(duration)
    assert float(np.linalg.norm(mixture - kept[0].audio)) < float(
        np.linalg.norm(mixture - base)
    )
    assert counts == {
        "duplicate_dropped": 0,
        "duplicate_merged": 1,
        "redundant_dropped": 0,
    }


def test_windowed_candidate_pruning_merges_disjoint_turns_of_same_speaker() -> None:
    """同一说话人的不重叠发言段要合并成一条轨道。"""
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(max_speakers=8)
    engine.sample_rate = 16000
    embedding = np.array([1.0, 0.0], dtype=np.float32)
    # 同一音色分别出现在 0～4 秒和 6～10 秒，中间完全沉默
    first_audio = np.zeros(10 * 16000, dtype=np.float32)
    first_audio[: 4 * 16000] = _tone(220.0, 0.2, 4.0)
    second_audio = np.zeros(10 * 16000, dtype=np.float32)
    second_audio[6 * 16000 :] = _tone(220.0, 0.2, 4.0)
    first = _SpeechCandidate(
        audio=first_audio,
        clips=((0.0, 4.0, 0.9),),
        embedding=embedding,
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=0.8,
        window_support=2,
        cluster_silhouette=0.4,
    )
    second = _SpeechCandidate(
        audio=second_audio,
        clips=((6.0, 10.0, 0.9),),
        embedding=embedding,
        confidence=0.9,
        origins=("sepformer:windowed_3mix",),
        window_evidence=0.7,
        window_support=2,
        cluster_silhouette=0.4,
    )

    kept, counts = engine._prune_windowed_candidates([second, first])

    # 两段各 4 秒合并后总时长应为 8 秒，计数记在 duplicate_merged 上
    assert len(kept) == 1
    assert kept[0].duration == pytest.approx(8.0)
    assert counts["duplicate_merged"] == 1
    assert counts["duplicate_dropped"] == 0
