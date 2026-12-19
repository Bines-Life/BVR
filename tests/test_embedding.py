from __future__ import annotations

import numpy as np
import pytest

from bvr.config import EngineConfig
from bvr.embedding import (
    FusedSpeakerEmbedder,
    extract_windows,
    l2_normalize,
    mean_pairwise_cosine,
    weighted_aggregate,
)


class FakeEmbedder:
    def __init__(self) -> None:
        self.lengths: list[int] = []

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        self.lengths.append(len(samples))
        offset = float(np.mean(samples) if len(samples) else 0.0)
        return l2_normalize(np.array([1.0, offset], dtype=np.float32))


def test_fused_cosine_combines_independent_model_scores() -> None:
    class SliceEmbedder:
        def __init__(self, start, dim):
            self.start, self.dim = start, dim

        def embed(self, samples, sample_rate):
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
    assert fused.embed(ref) @ vector == pytest.approx((3 * first + second) / 4)


def test_windows_are_exact_fixed_length_and_cover_tail() -> None:
    embedder = FakeEmbedder()
    config = EngineConfig(embedding_window_seconds=2.0, embedding_hop_seconds=1.0)
    samples = np.linspace(-0.1, 0.1, 49_000, dtype=np.float32)
    windows = extract_windows(embedder, samples, config)
    assert all(window.end_sample <= len(samples) for window in windows)
    assert all(
        window.padded_end_sample - window.start_sample == 32_000 for window in windows
    )
    assert windows[-1].end_sample == len(samples)
    assert set(embedder.lengths) == {32_000}


def test_short_audio_is_padded_to_exact_window() -> None:
    embedder = FakeEmbedder()
    windows = extract_windows(
        embedder, np.ones(12_000, dtype=np.float32) * 0.1, EngineConfig()
    )
    assert len(windows) == 1
    assert windows[0].end_sample == 12_000
    assert windows[0].padded_end_sample == 32_000
    assert windows[0].weight == pytest.approx(12_000 / 32_000)


def test_weighted_aggregate_normalizes_and_ignores_zero_weights() -> None:
    first = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    second = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    result = weighted_aggregate([first, second], [3.0, 1.0])
    assert float(np.linalg.norm(result)) == pytest.approx(1.0)
    assert result[0] > result[1]


def test_l2_normalize_does_not_overflow_large_finite_float32_vectors() -> None:
    vector = np.full(128, 1.0e38, dtype=np.float32)

    result = l2_normalize(vector)

    assert np.all(np.isfinite(result))
    assert float(np.linalg.norm(result.astype(np.float64))) == pytest.approx(1.0)
    assert np.allclose(result, 1.0 / np.sqrt(128.0))


def test_consistency_detects_two_different_clusters() -> None:
    a = l2_normalize(np.array([1.0, 0.0], dtype=np.float32))
    b = l2_normalize(np.array([0.0, 1.0], dtype=np.float32))
    assert mean_pairwise_cosine([a, a]) == pytest.approx(1.0)
    assert mean_pairwise_cosine([a, b]) == pytest.approx(0.0)


def test_consistency_uses_every_window_and_is_order_independent() -> None:
    rng = np.random.default_rng(57)
    vectors = [l2_normalize(v) for v in rng.normal(size=(65, 8))]
    expected = np.mean(
        [np.dot(v, w) for i, v in enumerate(vectors) for w in vectors[i + 1 :]]
    )
    assert mean_pairwise_cosine(vectors) == pytest.approx(expected, abs=1e-7)
    assert mean_pairwise_cosine(vectors[::2] + vectors[1::2]) == pytest.approx(
        expected, abs=1e-7
    )
