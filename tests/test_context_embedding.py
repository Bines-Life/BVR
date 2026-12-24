"""全上下文嵌入开关、拒绝容忍度限制和配方后缀的测试喵。"""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from bvr.config import EngineConfig
from bvr.decomposer import Decomposer, DecompositionConfig
from bvr.engine import VoiceprintEngine
from bvr.engine.types import (
    _AnalysisInternal,
    _RegionInternal,
    _WindowInternal,
)
from bvr.types import AnalysisReport, AnalysisStatus, QualityReport, RegionReport
from bvr.vad import SpeechSegment


def _region(
    *,
    accepted: bool = True,
    index: int = 0,
    start: float = 0.0,
    end: float = 2.0,
) -> _RegionInternal:
    """造一个带报告和窗口的内部区域；accepted=False 时没有嵌入、原因记为噪声主导。"""
    report = RegionReport(
        index=index,
        start_seconds=start,
        end_seconds=end,
        accepted=accepted,
        denoised=False,
        quality_score=0.9 if accepted else 0.0,
        raw_speech_probability=0.95,
        final_speech_probability=0.95,
        interference_probability=0.05,
        residual_interference_probability=0.05,
        reasons=() if accepted else ("noise_dominated",),
    )
    return _RegionInternal(
        report=report,
        embedding=np.array([0.0, 1.0], dtype=np.float32) if accepted else None,
        windows=(
            (
                _WindowInternal(
                    start_seconds=0.0,
                    end_seconds=2.0,
                    embedding=np.array([0.0, 1.0], dtype=np.float32),
                    weight=1.0,
                ),
            )
            if accepted
            else ()
        ),
    )


def test_full_context_eligibility_requires_gate_consistency_and_limits() -> None:
    """验证全上下文嵌入要求所有区域都被接受、语音占比够高且时长和区域数不超标。"""
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig()
    accepted = (_region(),)
    kwargs = {
        "duration_seconds": 30.0,
        "raw_region_count": 1,
        "regions": accepted,
        "speech_ratio": 0.80,
    }
    assert engine._can_use_full_context_embedding(**kwargs)
    # 只要有一块区域被拒、语音占比掉到 0.39、时长超 60 秒或原始区域数变成 2，都不行喵。
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "regions": (_region(accepted=False),)}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "speech_ratio": 0.39}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "duration_seconds": 60.01}
    )
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "raw_region_count": 2}
    )

    engine.config = EngineConfig(use_full_context_embedding=False)
    assert not engine._can_use_full_context_embedding(**kwargs)


def test_wespeaker_full_context_tolerates_minor_rejected_vad_region() -> None:
    """验证 wespeaker 英文模型允许少量被拒区域，但比例、单块时长和纯被拒仍要卡住。"""
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    accepted = _region(index=0, start=0.0, end=4.0)
    # 被拒的只有 0.5 秒，占比也低，属于可以容忍的小瑕疵喵。
    short_rejected = _region(accepted=False, index=1, start=4.0, end=4.5)
    kwargs = {
        "duration_seconds": 8.0,
        "raw_region_count": 2,
        "regions": (accepted, short_rejected),
        "speech_ratio": 0.5,
    }
    assert engine._can_use_full_context_embedding(**kwargs)

    too_much_rejected = _region(accepted=False, index=1, start=4.0, end=5.0)
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "regions": (accepted, too_much_rejected)}
    )
    short_accepted = _region(index=0, start=0.0, end=3.0)
    ratio_exceeded = _region(accepted=False, index=1, start=3.0, end=3.6)
    assert not engine._can_use_full_context_embedding(
        **{**kwargs, "regions": (short_accepted, ratio_exceeded)}
    )
    long_accepted = _region(index=0, start=0.0, end=10.0)
    long_rejected = _region(accepted=False, index=1, start=10.0, end=10.7)
    assert not engine._can_use_full_context_embedding(
        **{
            **kwargs,
            "duration_seconds": 20.0,
            "raw_region_count": 2,
            "regions": (long_accepted, long_rejected),
        }
    )
    only_rejected = _region(accepted=False, index=0, start=0.0, end=1.0)
    assert not engine._can_use_full_context_embedding(
        **{
            **kwargs,
            "raw_region_count": 1,
            "regions": (only_rejected,),
        }
    )


def test_rejection_tolerance_is_model_preset_and_explicitly_configurable() -> None:
    """验证拒绝容忍度按模型给预设（中文 0/0，英文 0.15/0.6），显式配置能覆盖且校验范围。"""
    default_chinese = EngineConfig()
    assert default_chinese.full_context_rejection_limits == (0.0, 0.0)
    english = EngineConfig(embedding_model="wespeaker_en_r34_lm")
    assert english.full_context_rejection_limits == (0.15, 0.6)
    explicit = EngineConfig(
        full_context_max_rejected_ratio=0.15,
        full_context_max_rejected_region_seconds=0.9,
    )
    assert explicit.full_context_rejection_limits == (0.15, 0.9)
    disabled = EngineConfig(
        embedding_model="wespeaker_en_r34_lm",
        full_context_max_rejected_ratio=0.0,
        full_context_max_rejected_region_seconds=0.0,
    )
    assert disabled.full_context_rejection_limits == (0.0, 0.0)
    # 关掉容忍度不应改变配方后缀，后缀只跟开关本身有关。
    assert disabled.embedding_recipe_suffix == default_chinese.embedding_recipe_suffix
    # 比例超过 1 或者单块时长超过 10 秒都属于非法配置喵。
    with pytest.raises(ValueError, match="ratio"):
        EngineConfig(full_context_max_rejected_ratio=1.1)
    with pytest.raises(ValueError, match="region_seconds"):
        EngineConfig(full_context_max_rejected_region_seconds=11.0)


def test_recipe_suffix_preserves_legacy_gallery_when_disabled() -> None:
    """验证旧版配方关闭后再开启全上下文时会带新后缀，关掉 gated 时追加以避免混库。"""
    legacy = EngineConfig(use_full_context_embedding=False)
    assert legacy.embedding_recipe_suffix == ":w2.000:h1.000:rms-20.0:peak-1.0"
    current = EngineConfig(legacy_raw_context=True)
    assert current.embedding_recipe_suffix.endswith(":ctx60.0:cr0.40:agg2")
    assert current.embedding_recipe_suffix != legacy.embedding_recipe_suffix
    english = EngineConfig(
        embedding_model="wespeaker_en_r34_lm", legacy_raw_context=True
    )
    assert english.embedding_recipe_suffix.endswith(
        ":ctx60.0:cr0.40:rr0.15:rs0.60:agg3"
    )
    assert english.embedding_recipe_suffix != current.embedding_recipe_suffix
    # 把 legacy_raw_context 关掉，就相当于多套一层 gated-enhancement，后缀继续加长。
    for previous in (current, english):
        assert replace(previous, legacy_raw_context=False).embedding_recipe_suffix == (
            previous.embedding_recipe_suffix + ":gated-enhancement"
        )


def test_match_threshold_uses_model_preset_unless_explicitly_overridden() -> None:
    """验证匹配阈值按模型给预设，显式传入的值优先。"""
    assert EngineConfig(embedding_model="campplus").match_threshold == 0.50
    assert EngineConfig(embedding_model="eres2net_base").match_threshold == 0.525
    assert EngineConfig(embedding_model="wespeaker_en_r34_lm").match_threshold == 0.42
    assert (
        EngineConfig(
            embedding_model="wespeaker_en_r34_lm", match_threshold=0.47
        ).match_threshold
        == 0.47
    )


class _FakeGallery:
    """假声纹库：只把最近一次注册的嵌入和元数据记下来，永远返回未替换。"""

    def __init__(self) -> None:
        """初始化两个空槽位，等着 `upsert_profile` 往里填。"""
        self.embedding: np.ndarray | None = None
        self.metadata: dict | None = None

    def upsert_profile(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        *,
        display_name: str | None = None,
        threshold: float | None = None,
        metadata: dict | None = None,
        enrollments: list[dict] | None = None,
        replace: bool = False,
    ) -> bool:
        """记下嵌入（转成 float32）和元数据，返回 False 表示这次不是覆盖写入。"""
        self.embedding = np.asarray(embedding, dtype=np.float32)
        self.metadata = metadata
        return False


def _sample_analysis() -> _AnalysisInternal:
    """造一份分析结果：一个被接受的 2 秒区域，嵌入指向 [1, 0] 方向喵。"""
    region = _region()
    report = AnalysisReport(
        status=AnalysisStatus.READY,
        reason="speech_ready",
        duration_seconds=2.0,
        speech_seconds=1.5,
        speech_ratio=0.75,
        quality=QualityReport(
            accepted=True,
            score=0.9,
            peak_dbfs=-6.0,
            rms_dbfs=-20.0,
            clipping_ratio=0.0,
        ),
        regions=(region.report,),
        model_id="test",
    )
    return _AnalysisInternal(
        report=report,
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        windows=region.windows,
        regions=(region,),
        consistency=1.0,
    )


@pytest.mark.parametrize("enabled, expected", [(True, [1.0, 0.0]), (False, [0.0, 1.0])])
def test_enrollment_aggregates_sample_embeddings_only_with_full_context(
    enabled: bool, expected: list[float]
) -> None:
    """验证注册聚合只在开启全上下文时采用样本嵌入，否则走门控窗口聚合，元数据也跟着变。"""
    gallery = _FakeGallery()
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(use_full_context_embedding=enabled)
    engine._gallery = gallery
    engine._gallery_lock = threading.RLock()
    engine._analyze_internal = lambda source: _sample_analysis()  # type: ignore[method-assign]

    engine.enroll("alice", ["a.wav", "b.wav"])

    assert gallery.embedding is not None
    np.testing.assert_allclose(gallery.embedding, expected, atol=1e-6)
    assert gallery.metadata is not None
    # 两种聚合方式的标签和注册版本号都不同，方便以后区分旧声纹喵。
    assert gallery.metadata["embedding_aggregation"] == (
        "full_context_v1" if enabled else "gated_windows_v1"
    )
    assert gallery.metadata["enrollment_version"] == (2 if enabled else 1)


class _WholeSegmenter:
    """假 VAD：把整段输入都当成一个语音段。"""

    def segments(
        self, samples: np.ndarray, sample_rate: int = 16000
    ) -> list[SpeechSegment]:
        """返回覆盖全部样本的单个 `SpeechSegment`。"""
        return [SpeechSegment(0, len(samples))]


class _LengthEmbedder:
    """假嵌入器：按输入长度决定返回哪个方向，超过 40000 点才给 [1, 0]。"""

    model_id = "fake-embedder"
    dim = 2

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """输入够长（超过 2.5 秒）返回 [1, 0]，否则返回 [0, 1]，用来辨认可走全上下文喵。"""
        if len(samples) > 40000:
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


@pytest.mark.parametrize("enabled", [True, False])
def test_analyze_uses_recording_embedding_only_when_enabled(
    tmp_path: Path, enabled: bool
) -> None:
    """验证整段录音嵌入只在开启全上下文时被使用，关闭时退回窗口嵌入。"""
    seconds = 4
    samples = (0.1 * np.sin(np.linspace(0.0, 100.0, seconds * 16000))).astype(
        np.float32
    )
    path = tmp_path / "speech.wav"
    sf.write(path, samples, 16000)

    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(
        enable_semantic_filter=False,
        enable_denoiser=False,
        use_full_context_embedding=enabled,
        num_threads=1,
    )
    engine._segmenter = _WholeSegmenter()  # type: ignore[assignment]
    engine._semantic = None
    engine._denoiser = None
    engine._embedder = _LengthEmbedder()  # type: ignore[assignment]
    engine._speaker_model_id = "fake-embedder"

    internal = engine._analyze_internal(path)

    assert internal.report.status is AnalysisStatus.READY
    assert internal.embedding is not None
    # 4 秒共 64000 点，仅开启全上下文时才会把整段交给假嵌入器拿到 [1, 0]。
    np.testing.assert_allclose(
        internal.embedding, [1.0, 0.0] if enabled else [0.0, 1.0], atol=1e-6
    )


def test_decomposer_track_embedding_uses_shared_context_policy() -> None:
    """验证分解器给轨道做嵌入时沿用同一套全上下文策略：区间够长才用整段。"""
    decomposer = object.__new__(Decomposer)
    decomposer.config = DecompositionConfig()
    decomposer._engine_config = EngineConfig(use_full_context_embedding=True)
    decomposer.sample_rate = 16000
    decomposer._embedder = _LengthEmbedder()  # type: ignore[assignment]
    audio = np.ones(4 * 16000, dtype=np.float32) * 0.1

    # 0～2 秒覆盖 32000 点，会走全上下文给 [1, 0]；0～1 秒只有 16000 点，走窗口给 [0, 1]。
    full = decomposer._embed_track(audio, [(0.0, 2.0)])
    gated = decomposer._embed_track(audio, [(0.0, 1.0)])

    np.testing.assert_allclose(full, [1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(gated, [0.0, 1.0], atol=1e-6)
