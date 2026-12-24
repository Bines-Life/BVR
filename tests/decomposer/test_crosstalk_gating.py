"""串扰门控测试：低一致性区间该裁掉、整条都不匹配就拒收、最终 track 也要过闸喵。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.decomposer.types import _SpeechCandidate
from bvr.separation import DiarizationResult, DiarizationSegment

from .helpers import (
    _FrequencyEmbedder,
    _tone,
)


def test_crosstalk_gate_removes_low_consistency_region() -> None:
    """验证与目标 speaker 一致性低的区间被裁掉，保留部分重新给出 embedding。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        extraction_consistency_threshold=0.35,
        extraction_consistency_margin=0.05,
        enable_crosstalk_gating=True,
    )
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
    )
    decomposer._embedder = _FrequencyEmbedder()
    # 前 2 秒是 220 Hz 目标声，后 2 秒是 440 Hz 串扰
    audio = np.concatenate([_tone(220, 0.12, 2.0), _tone(440, 0.12, 2.0)])
    candidate = _SpeechCandidate(
        audio=audio,
        clips=((0.0, 2.0, 0.95), (2.0, 4.0, 0.90)),
        embedding=np.array([0.2, 0.98], dtype=np.float32),
        confidence=0.95,
        origins=("diarization:0+voxlock",),
        cluster_id=0,
        cluster_similarity=0.80,
        competitor_similarity=0.20,
    )

    gated = decomposer._gate_candidate_regions(
        candidate,
        np.array([1.0, 0.0], dtype=np.float32),
        [np.array([0.0, 1.0], dtype=np.float32)],
    )

    assert gated is not None
    assert gated.cluster_id == 0
    assert gated.duration == pytest.approx(2.0, abs=0.05)
    assert gated.crosstalk_gated_seconds == pytest.approx(2.0, abs=0.05)
    assert gated.clips[0][0] == pytest.approx(0.0, abs=0.02)
    assert gated.clips[-1][1] <= 2.02
    assert float(np.max(np.abs(gated.audio[32000:]))) == 0.0
    assert gated.embedding[0] > 0.98
    assert gated.cluster_similarity == 0.80


def test_crosstalk_gate_rejects_track_when_no_region_matches_target() -> None:
    """验证整条 track 都与目标不符时门控返回 None，直接拒收。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=False,
    )
    decomposer._embedder = _FrequencyEmbedder()
    candidate = _SpeechCandidate(
        audio=_tone(440, 0.12, 2.0),
        clips=((0.0, 2.0, 0.9),),
        embedding=np.array([0.0, 1.0], dtype=np.float32),
        confidence=0.9,
        origins=("diarization:0+voxlock",),
    )

    assert (
        decomposer._gate_candidate_regions(
            candidate,
            np.array([1.0, 0.0], dtype=np.float32),
            [np.array([0.0, 1.0], dtype=np.float32)],
        )
        is None
    )


def test_extraction_consistency_gates_crosstalk_in_final_track() -> None:
    """验证开启一致性强制检查时，最终 track 里混入的对手声被裁掉，residual 干净。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig(
        num_speakers=1,
        max_speakers=1,
        enable_blind_speaker_discovery=False,
        enable_crosstalk_gating=True,
        enforce_extraction_consistency=True,
        extraction_consistency_threshold=0.35,
        extraction_consistency_margin=0.05,
        diarization_boundary_padding_seconds=0.0,
    )
    decomposer.sample_rate = 16000
    decomposer._engine_config = EngineConfig(
        embedding_window_seconds=1.0,
        embedding_hop_seconds=0.5,
        use_full_context_embedding=True,
    )
    decomposer._embedder = _FrequencyEmbedder()
    decomposer._semantic = None
    decomposer._gallery = None
    decomposer._gallery_warning = ""
    target = _tone(220, 0.12, 3.0)
    # 0.2 秒静音把目标声和 1 秒的 440 Hz 对手隔开
    silence = np.zeros(3200, dtype=np.float32)
    rival = _tone(440, 0.03, 1.0)
    mixture = np.concatenate([target, silence, rival])

    def vad(audio: np.ndarray, sample_rate: int):
        """VAD 替身：给出目标段和对手段两个区间。"""
        return [
            SimpleNamespace(start_sample=0, end_sample=48000),
            SimpleNamespace(start_sample=51200, end_sample=67200),
        ]

    decomposer._segmenter = SimpleNamespace(segments=vad)
    decomposer._diarizer = SimpleNamespace(
        process=lambda audio, sample_rate: DiarizationResult(
            segments=(DiarizationSegment(0.0, 4.2, 0),),
            num_speakers=1,
        )
    )
    decomposer._extractor = SimpleNamespace(
        extract=lambda samples, reference=None: samples.copy()
    )

    candidates, residual, warnings = decomposer._extract_speech_tracks(mixture)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.cluster_id == 0
    assert candidate.duration == pytest.approx(3.0, abs=0.08)
    assert candidate.crosstalk_gated_seconds == pytest.approx(1.0, abs=0.08)
    assert candidate.clips[-1][1] <= 3.03
    assert "extraction_cluster_mismatch:1" not in warnings
    assert float(np.sqrt(np.mean(residual[:46000] ** 2))) < 0.005
