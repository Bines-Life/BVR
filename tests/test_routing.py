"""降噪与语义打分的路由逻辑：什么时候该用降噪后的音频，什么时候直接判负喵。"""

from __future__ import annotations

import numpy as np

from bvr.config import DenoiseMode, EngineConfig
from bvr.engine import VoiceprintEngine
from bvr.types import SemanticAssessment


class FakeSemantic:
    """假语义模型：按预设顺序逐个吐出 `SemanticAssessment`。"""

    def __init__(self, values):
        """把预设结果列表变成迭代器，方便每次 `assess` 取下一个。"""
        self.values = iter(values)

    def assess(self, samples, sample_rate=16000):
        """忽略输入音频，直接返回下一个预设评估结果。"""
        return next(self.values)


class FakeDenoiser:
    """假降噪器：只记录被调用次数，并原样返回输入。"""

    def __init__(self):
        """调用计数从零开始。"""
        self.calls = 0

    def denoise(self, samples, sample_rate=16000):
        """计一次数并把输入转成 float32 数组返回，用来判断有没有真的走过降噪。"""
        self.calls += 1
        return np.asarray(samples, dtype=np.float32)


def engine_with(final, mode=DenoiseMode.AUTO):
    """绕过构造函数拼一个最小 engine，语义模型只给一条预设结果 `final`。"""
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(denoise_mode=mode, num_threads=1)
    engine._semantic = FakeSemantic([final])
    engine._denoiser = FakeDenoiser()
    return engine


def test_clean_speech_uses_raw_audio_without_denoising() -> None:
    """干净语音直接用原始音频，不许碰降噪器。"""
    engine = engine_with(
        SemanticAssessment(speech_probability=0.99, interference_probability=0.0),
    )
    raw = np.ones(16000, dtype=np.float32) * 0.1
    selected = engine._select_variant(
        raw, SemanticAssessment(speech_probability=0.99, interference_probability=0.01)
    )
    assert selected is not None
    # 返回值第二项表示「是否用了降噪」，这里必须是 False。
    assert selected[1] is False
    assert engine._denoiser.calls == 0


def test_low_raw_speech_evidence_never_uses_denoiser_hallucination() -> None:
    """原始音频几乎没有语音证据时直接判负，绝不能拿降噪幻觉当救命稻草。"""
    engine = object.__new__(VoiceprintEngine)
    engine.config = EngineConfig(denoise_mode=DenoiseMode.AUTO, num_threads=1)
    # 这里语义结果列表是空的：一旦真去调 assess 就会抛错，正好当断言用。
    engine._semantic = FakeSemantic([])
    engine._denoiser = FakeDenoiser()
    raw = np.ones(16000, dtype=np.float32) * 0.05
    result = engine._select_variant(
        raw,
        SemanticAssessment(speech_probability=0.03, interference_probability=0.9),
    )
    assert result is None
    assert engine._denoiser.calls == 0


def test_denoising_rescues_speech_with_real_raw_evidence() -> None:
    """原始音频还有真语音证据时，可以靠降噪救回来，并打上对应标记。"""
    engine = engine_with(
        SemanticAssessment(speech_probability=0.90, interference_probability=0.05),
    )
    raw = np.ones(16000, dtype=np.float32) * 0.05
    result = engine._select_variant(
        raw, SemanticAssessment(speech_probability=0.20, interference_probability=0.70)
    )
    assert result is not None
    # 这次第二项是 True，说明走的是降噪后的变体。
    assert result[1] is True
    assert "denoised_for_embedding" in result[4]
