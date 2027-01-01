"""diarization 路由测试：身份映射、参考声提取、SepFormer 路径和 track 元信息都在这喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.four_dialogue import ORIGIN as FOUR_ORIGIN
from bvr.decomposer.single_vad import ORIGIN as SINGLE_ORIGIN
from bvr.decomposer.types import _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment
from bvr.timeline import RenderMode

from .helpers import (
    _FrequencyEmbedder,
    _tone,
)


def test_known_identity_mapping_uses_selected_model_threshold() -> None:
    """验证已知身份映射会采用所选模型自己的阈值，gallery 没给阈值也能认人。"""
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=1: [
            {
                # score 0.44 配 wespeaker 的阈值应当算命中
                "score": 0.44,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            }
        ]
    )
    candidate = SimpleNamespace(
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        speaker_id=None,
        display_name=None,
        identity_score=None,
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id == "alice"
    assert candidate.identity_score == 0.44


def test_extraction_uses_only_reliable_diarization_segments() -> None:
    """验证提取阶段只拿 reliable_segments，负置信度的重指派段被剔除，其余元信息保留。"""
    reliable = DiarizationSegment(0.0, 2.0, 0, confidence=0.8)
    # 负 confidence 表示这个片段不可靠，提取时不该用
    reassigned = DiarizationSegment(2.0, 2.4, 0, confidence=-2.0)
    raw = DiarizationSegment(0.0, 2.4, 0, confidence=0.8)
    diarization = DiarizationResult(
        segments=(reliable, reassigned),
        reliable_segments=(reliable,),
        raw_segments=(raw,),
        num_speakers=2,
        clustering={"kept_embeddings": 6, "reassigned_embeddings": 1},
    )

    extraction = Decomposer._extraction_diarization(diarization)

    assert extraction is not None
    assert extraction.segments == (reliable,)
    assert extraction.reliable_segments == (reliable,)
    assert extraction.raw_segments == (raw,)
    assert extraction.num_speakers == 2
    assert extraction.clustering == diarization.clustering
    assert Decomposer._extraction_diarization(None) is None


def test_long_unknown_two_speaker_prefers_raw_diarization_references() -> None:
    """验证长音频未知人数双人场景优先用 raw diarization 参考，且不惊动 SepFormer。"""
    sample_rate = 16000
    duration = 30.0
    mixture = np.zeros(round(duration * sample_rate), dtype=np.float32)
    # 1.0~1.8 秒放 220 Hz，2.0~5.0 秒放 440 Hz，其余是静音
    for start, end, frequency in (
        (1.0, 1.8, 220.0),
        (2.0, 5.0, 440.0),
    ):
        first = round(start * sample_rate)
        last = round(end * sample_rate)
        mixture[first:last] = _tone(frequency, 0.1, (last - first) / sample_rate)
    # raw 段边界更贴合真实语音，reliable 段则被过度拉长
    raw = (
        DiarizationSegment(1.0, 1.8, 0),
        DiarizationSegment(2.0, 5.0, 1),
    )
    reliable = (
        DiarizationSegment(0.0, 1.9, 0),
        DiarizationSegment(0.0, 5.25, 1),
    )

    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=False,
        num_speakers=-1,
        max_speakers=8,
        min_speaker_track_seconds=0.3,
    )
    engine.sample_rate = sample_rate
    engine._engine_config = EngineConfig(auto_download=False)
    engine._embedder = _FrequencyEmbedder()
    engine._semantic = None
    engine._gallery = None
    engine._diarizer = SimpleNamespace(
        process=lambda audio, rate: DiarizationResult(
            segments=reliable,
            reliable_segments=reliable,
            raw_segments=raw,
            num_speakers=2,
        )
    )
    reference_frequencies: list[float] = []

    def extract(samples: np.ndarray, reference=None) -> np.ndarray:
        """按 reference 的声纹判断该提取 220 还是 440 Hz，并记录选择结果。"""
        assert reference is not None
        embedding = engine._embedder.embed(reference, sample_rate)
        frequency = 220.0 if embedding[0] > embedding[1] else 440.0
        reference_frequencies.append(frequency)
        return _tone(frequency, 0.05, len(samples) / sample_rate)

    def analyze(audio: np.ndarray, origin: str) -> _SpeechCandidate:
        """按提取音频的频率给候选打上对应的时间 clip。"""
        embedding = engine._embedder.embed(audio[:sample_rate], sample_rate)
        frequency = 220.0 if embedding[0] > embedding[1] else 440.0
        clips = ((1.0, 1.8, 0.9),) if frequency == 220.0 else ((2.0, 5.0, 0.9),)
        return _SpeechCandidate(
            audio=audio,
            clips=clips,
            embedding=embedding,
            confidence=0.9,
            origins=(origin,),
        )

    engine._extractor = SimpleNamespace(extract=extract)
    engine._analyze_candidate = analyze
    engine._gate_candidate_regions = lambda candidate, target, rivals: candidate
    engine._blind_separator = SimpleNamespace(
        num_sources=3,
        separate=lambda samples: pytest.fail(
            "long unknown two-speaker route must not invoke SepFormer"
        ),
    )

    candidates, residual, warnings = engine._extract_speech_tracks(mixture)

    assert reference_frequencies == [220.0, 440.0]
    assert warnings == []
    assert len(candidates) == 2
    assert [candidate.origins for candidate in candidates] == [
        ("diarization:0+voxlock",),
        ("diarization:1+voxlock",),
    ]
    assert residual.shape == mixture.shape


@pytest.mark.parametrize(
    "duration,num_speakers",
    [
        (12.0, -1),
        (30.0, 2),
    ],
)
def test_sepformer_route_remains_for_short_or_explicit_two_speaker_inputs(
    duration: float, num_speakers: int
) -> None:
    """验证短音频或显式指定双人时仍走 SepFormer 路径，不被 diarization 回退顶替。"""
    sample_rate = 16000
    mixture = np.full(round(duration * sample_rate), 0.05, dtype=np.float32)
    diarization = DiarizationResult(
        segments=(
            DiarizationSegment(0.0, 2.0, 0),
            DiarizationSegment(2.0, 4.0, 1),
        ),
        num_speakers=2,
    )
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig(
        auto_download=False,
        enable_music_separation=False,
        num_speakers=num_speakers,
        max_speakers=8,
    )
    engine.sample_rate = sample_rate
    engine._engine_config = EngineConfig(auto_download=False)
    engine._embedder = _FrequencyEmbedder()
    engine._semantic = None
    engine._gallery = None
    engine._diarizer = SimpleNamespace(process=lambda audio, rate: diarization)
    engine._extractor = SimpleNamespace(
        extract=lambda *args, **kwargs: pytest.fail(
            "diarization fallback must not replace SepFormer"
        )
    )
    engine._blind_separator = SimpleNamespace(num_sources=3)
    initial_calls = 0

    def separate_initial(
        samples,
        prototypes,
        diarization_cluster_ids,
        estimated_target,
        next_cluster_id,
    ):
        """替身初始分离：返回两路 SepFormer 来源的候选并记录调用次数。"""
        nonlocal initial_calls
        initial_calls += 1
        candidates = [
            _SpeechCandidate(
                audio=np.zeros_like(samples),
                clips=((index * 2.0, index * 2.0 + 2.0, 0.9),),
                embedding=np.eye(2, dtype=np.float32)[index],
                confidence=0.9,
                origins=("sepformer:sepformer_3mix",),
                cluster_id=index,
            )
            for index in range(2)
        ]
        return samples.copy(), candidates, 2, set(), 0, False

    engine._separate_initial_speakers = separate_initial

    candidates, _, _ = engine._extract_speech_tracks(mixture)

    assert initial_calls == 1
    assert len(candidates) == 2
    assert all(
        candidate.origins == ("sepformer:sepformer_3mix",) for candidate in candidates
    )


def test_known_identity_mapping_withholds_close_candidates() -> None:
    """验证 gallery 前两名分数太接近时不下结论，标记 identity_ambiguous。"""
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
    engine._gallery = SimpleNamespace(
        search=lambda embedding, top_k=2: [
            {
                # 0.58 和 0.55 只差 0.03，谁都不服谁
                "score": 0.58,
                "threshold": None,
                "speaker_id": "alice",
                "display_name": "Alice",
            },
            {
                "score": 0.55,
                "threshold": None,
                "speaker_id": "bob",
                "display_name": "Bob",
            },
        ]
    )
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    engine._assign_known_identities([candidate])

    assert candidate.speaker_id is None
    assert candidate.display_name is None
    assert candidate.identity_score is None
    assert candidate.identity_ambiguous is True


def test_speech_track_models_report_actual_diarization_embedding() -> None:
    """验证 diarization 来源的 track 上报的是配置里指定的 embedding 模型名。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(diarization_embedding="eres2net_base")
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == (
        "pyannote-segmentation-3.0",
        "eres2net_base",
        "voxlock",
    )


def test_sepformer_tracks_are_reported_as_blind_separated_stems() -> None:
    """验证 SepFormer 来源的 track 标成盲分离 stem，并在 notes 里写明。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("sepformer:sepformer_3mix",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("sepformer-libri3mix", "eres2net_base")
    assert tracks[0].render_mode.value == "separated_stem"
    assert "blind source separated" in tracks[0].notes


def test_four_speaker_estimates_are_stems_and_vad_excerpts_remain_slices():
    engine = object.__new__(Decomposer)
    engine.config = DecompositionConfig()
    candidates = [
        _SpeechCandidate(
            audio=_tone(200 + i * 100, 0.1, 2.0),
            clips=((0.0, 2.0, 0.9),),
            embedding=np.eye(4, dtype=np.float32)[i],
            confidence=0.9,
            origins=(FOUR_ORIGIN,),
        )
        for i in range(4)
    ]
    tracks = engine._speech_rendered_tracks(candidates, 1.0, 2.0)
    assert len(tracks) == 4
    for source, track in zip(candidates, tracks, strict=True):
        assert track.render_mode is RenderMode.SEPARATED_STEM
        assert {"sepformer-libri3mix", "convtasnet-libri3mix-16k"} <= set(track.models)
        assert f"origin={FOUR_ORIGIN}" in track.notes
        np.testing.assert_array_equal(track.audio, source.audio)

    candidates[0].origins = (SINGLE_ORIGIN,)
    (excerpt,) = engine._speech_rendered_tracks(candidates[:1], 1.0, 2.0)
    assert excerpt.render_mode is RenderMode.REGION_SLICE


def test_ambiguous_identity_is_visible_in_track_notes() -> None:
    """验证身份存疑的候选在 track 上保持匿名，并把原因写进 notes。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    decomposer._identity_config = EngineConfig()
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
        identity_ambiguous=True,
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].speaker_id is None
    assert tracks[0].identity_score is None
    assert "identity withheld: ambiguous gallery assignment" in tracks[0].notes


def test_near_tied_tracks_claiming_one_profile_both_stay_anonymous() -> None:
    """验证两条 track 抢同一个身份且分数几乎一样时，两条都保持匿名并给出警告。"""
    engine = object.__new__(Decomposer)
    engine._engine_config = EngineConfig()
    engine._identity_config = engine._engine_config
    engine._track_identity_embedding = lambda c: c.embedding
    engine._gallery = SimpleNamespace(
        search=lambda vector, top_k: [
            {
                "speaker_id": "alice",
                "display_name": "Alice",
                "threshold": None,
                "score": float(vector[0]),
            }
        ]
    )
    # 0.87 与 0.89 相差无几，都指向 alice
    candidates = [
        _SpeechCandidate(np.zeros(1600), ((0, 0.1, 0.9),), np.array([score]), 0.9, ())
        for score in (0.87, 0.89)
    ]
    assert engine._assign_known_identities(candidates) == [
        "ambiguous_speaker_identities:2"
    ]
    assert all(c.speaker_id is None and c.identity_ambiguous for c in candidates)


def test_blind_extraction_records_voiceprint_model_used_for_analysis() -> None:
    """验证盲提取的 track 会记录分析时实际用的 voiceprint 模型。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(voiceprint_model="wespeaker_en_r34_lm")
    candidate = _SpeechCandidate(
        audio=np.ones(1600, dtype=np.float32) * 0.1,
        clips=((0.0, 0.1, 0.9),),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        confidence=0.9,
        origins=("voxlock:blind_peel",),
    )

    tracks = decomposer._speech_rendered_tracks([candidate], 1.0, 0.1)

    assert tracks[0].models == ("voxlock", "wespeaker_en_r34_lm")
