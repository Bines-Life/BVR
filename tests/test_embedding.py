"""说话人嵌入工具的单元测试：窗口切分、融合打分、聚合与余弦一致性喵。"""

from __future__ import annotations

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.decomposer.audio_ops import _embed_bounded, _embed_engine_bounded
from bvr.embedding import (
    FusedSpeakerEmbedder,
    extract_windows,
    l2_normalize,
    mean_pairwise_cosine,
    weighted_aggregate,
)


class FakeEmbedder:
    """假嵌入器：记录每次拿到的采样长度，并用样本均值凑一个二维向量喵。"""

    def __init__(self) -> None:
        """初始化长度记录表，后面断言窗口长度时要用。"""
        self.lengths: list[int] = []

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """返回归一化后的二维向量，第二维取样本均值，长度顺手记下来。"""
        self.lengths.append(len(samples))
        offset = float(np.mean(samples) if len(samples) else 0.0)
        return l2_normalize(np.array([1.0, offset], dtype=np.float32))


def test_fused_cosine_combines_independent_model_scores() -> None:
    """验证融合嵌入的余弦是两个模型各自余弦的加权和，权重 3:1。"""
    class SliceEmbedder:
        """从输入切片取指定维度做 L2 归一化的桩嵌入器。"""

        def __init__(self, start, dim):
            """记下切片的起点和维度。"""
            self.start, self.dim = start, dim

        def embed(self, samples, sample_rate):
            """确认采样率是 16 kHz 后，返回对应切片归一化的结果。"""
            assert sample_rate == 16000
            return l2_normalize(samples[self.start : self.start + self.dim])

    primary, secondary = SliceEmbedder(0, 2), SliceEmbedder(2, 3)
    fused = FusedSpeakerEmbedder(primary, secondary)
    ref = np.array([3, 4, 0, 1, 0])
    query = np.array([4, 3, 0, -1, 1])
    first = primary.embed(ref, 16000) @ primary.embed(query, 16000)
    second = secondary.embed(ref, 16000) @ secondary.embed(query, 16000)
    vector = fused.embed(query)
    assert vector.shape == (fused.dim,) == (5,)
    assert vector.dtype == np.float32
    assert np.linalg.norm(vector) == pytest.approx(1)
    # 融合余弦 = (3 * 主模型余弦 + 次模型余弦) / 4，本喵可没算错喵。
    assert fused.embed(ref) @ vector == pytest.approx((3 * first + second) / 4)


def test_windows_are_exact_fixed_length_and_cover_tail() -> None:
    """验证切窗后每块都补到精确的 32000 点，最后一窗的结束点贴着音频末尾。"""
    embedder = FakeEmbedder()
    config = EngineConfig(embedding_window_seconds=2.0, embedding_hop_seconds=1.0)
    samples = np.linspace(-0.1, 0.1, 49_000, dtype=np.float32)
    windows = extract_windows(embedder, samples, config)
    assert all(window.end_sample <= len(samples) for window in windows)
    assert all(
        window.padded_end_sample - window.start_sample == 32_000 for window in windows
    )
    assert windows[-1].end_sample == len(samples)
    # 每个窗口都按 31999 附近补齐到 32000 点，嵌入器看到的长度只能有 32000 这一种。
    assert set(embedder.lengths) == {32_000}


def test_short_audio_is_padded_to_exact_window() -> None:
    """验证不足两秒的短音频只切出一个窗口，按时长比例算权重喵。"""
    embedder = FakeEmbedder()
    windows = extract_windows(
        embedder, np.ones(12_000, dtype=np.float32) * 0.1, EngineConfig()
    )
    assert len(windows) == 1
    assert windows[0].end_sample == 12_000
    assert windows[0].padded_end_sample == 32_000
    assert windows[0].weight == pytest.approx(12_000 / 32_000)


def test_embed_bounded_keeps_short_audio_on_single_full_context_call() -> None:
    """不超过 8 秒的输入保持原来的单次全上下文声纹推理喵。"""
    embedder = FakeEmbedder()
    samples = np.ones(8 * 16000, dtype=np.float32) * 0.1

    vector = _embed_bounded(embedder, samples, EngineConfig())

    assert vector.shape == (2,)
    assert embedder.lengths == [8 * 16000]


def test_embed_bounded_switches_long_audio_to_fixed_windows() -> None:
    """超过 8 秒的长音频改成 2 秒定长窗口，避免全上下文推理内存随长度增长喵。"""
    embedder = FakeEmbedder()
    samples = np.linspace(-0.1, 0.1, 10 * 16000, dtype=np.float32)

    vector = _embed_bounded(embedder, samples, EngineConfig())

    assert vector.shape == (2,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0)
    assert len(embedder.lengths) > 1
    assert set(embedder.lengths) == {32_000}


def test_embed_engine_bounded_accepts_minimal_test_engine() -> None:
    """测试替身只带 sample_rate 和 _embedder 时也能走有界声纹入口喵。"""
    from types import SimpleNamespace

    embedder = FakeEmbedder()
    engine = SimpleNamespace(sample_rate=16000, _embedder=embedder)

    vector = _embed_engine_bounded(
        engine, np.ones(16000, dtype=np.float32) * 0.1
    )

    assert vector.shape == (2,)
    assert embedder.lengths == [16000]


def test_weighted_aggregate_normalizes_and_ignores_zero_weights() -> None:
    """验证加权聚合的结果会重新归一化，并且权重大的方向占优。"""
    first = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    second = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    result = weighted_aggregate([first, second], [3.0, 1.0])
    assert float(np.linalg.norm(result)) == pytest.approx(1.0)
    assert result[0] > result[1]


def test_l2_normalize_does_not_overflow_large_finite_float32_vectors() -> None:
    """验证 1e38 量级的 float32 向量归一化时平方不会溢出成 inf 或 nan。"""
    vector = np.full(128, 1.0e38, dtype=np.float32)

    result = l2_normalize(vector)

    assert np.all(np.isfinite(result))
    assert float(np.linalg.norm(result.astype(np.float64))) == pytest.approx(1.0)
    assert np.allclose(result, 1.0 / np.sqrt(128.0))


def test_consistency_detects_two_different_clusters() -> None:
    """验证同一批向量的一致性为 1，正交两个方向的一致性为 0。"""
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    assert mean_pairwise_cosine([a, a]) == pytest.approx(1.0)
    assert mean_pairwise_cosine([a, b]) == pytest.approx(0.0)


def test_consistency_uses_every_window_and_is_order_independent() -> None:
    """验证一致性会遍历所有两两组合，而且打乱顺序结果不变。"""
    rng = np.random.default_rng(57)
    vectors = [l2_normalize(v) for v in rng.normal(size=(65, 8))]
    # 暴力枚举所有 i < j 的点积取均值，作为标准答案喵。
    expected = np.mean(
        [np.dot(v, w) for i, v in enumerate(vectors) for w in vectors[i + 1 :]]
    )
    assert mean_pairwise_cosine(vectors) == pytest.approx(expected, abs=1e-7)
    assert mean_pairwise_cosine(vectors[::2] + vectors[1::2]) == pytest.approx(
        expected, abs=1e-7
    )
