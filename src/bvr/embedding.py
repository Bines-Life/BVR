"""Speaker embeddings and fixed-length window aggregation."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .audio import normalize_level
from .config import EngineConfig
from .errors import ModelError
from .models import SPEAKER_MODEL_IDS, ModelPaths, speaker_model_components


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    # Compute the norm in float64: valid model outputs can contain large
    # float32 values whose squared norm overflows in float32.
    norm = float(np.linalg.norm(array.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("无法归一化零向量或非有限向量")
    return np.ascontiguousarray(array.astype(np.float64) / norm, dtype=np.float32)


def weighted_aggregate(
    embeddings: list[np.ndarray], weights: list[float]
) -> np.ndarray:
    if not embeddings or len(embeddings) != len(weights):
        raise ValueError("嵌入与权重不能为空且长度必须一致")
    total = 0.0
    accumulated = np.zeros_like(embeddings[0], dtype=np.float64)
    for embedding, weight in zip(embeddings, weights):
        value = float(weight)
        if value <= 0.0 or not np.isfinite(value):
            continue
        accumulated += l2_normalize(embedding).astype(np.float64) * value
        total += value
    if total <= 0.0:
        raise ValueError("没有正权重可用于聚合")
    return l2_normalize(accumulated.astype(np.float32))


def mean_cosines_to_others(embeddings: list[np.ndarray]) -> np.ndarray:
    """Each vector's mean cosine to all other vectors, in linear time."""
    if len(embeddings) < 2:
        return np.ones(len(embeddings), dtype=np.float64)
    unit = np.stack([l2_normalize(item) for item in embeddings]).astype(np.float64)
    # Dot with the sum of all vectors, then subtract each vector's self-dot.
    others = unit @ unit.sum(axis=0) - np.einsum("ij,ij->i", unit, unit)
    return np.clip(others / (len(unit) - 1), -1.0, 1.0)


def mean_pairwise_cosine(embeddings: list[np.ndarray]) -> float:
    if len(embeddings) < 2:
        return 1.0
    return float(np.mean(mean_cosines_to_others(embeddings)))


@dataclass(frozen=True)
class EmbeddingWindow:
    start_sample: int
    end_sample: int
    padded_end_sample: int
    embedding: np.ndarray
    weight: float


class CamPlusEmbedder:
    """sherpa-onnx speaker embedding extractor (CAM++, ERes2Net, or WeSpeaker)."""

    def __init__(
        self,
        model_path: Path | str,
        config: EngineConfig,
        *,
        model_id: str | None = None,
    ):
        self.model_path = Path(model_path)
        self.model_id = model_id or SPEAKER_MODEL_IDS["campplus"]
        if not self.model_path.is_file():
            raise ModelError(f"说话人嵌入模型不存在：{self.model_path}")
        extractor_config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=config.num_threads,
            debug=False,
            provider=config.provider,
        )
        if not extractor_config.validate():
            raise ModelError("说话人嵌入模型配置无效")
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(extractor_config)
        self.dim = int(self._extractor.dim)
        if self.dim <= 0:
            raise ModelError("说话人嵌入模型返回了无效嵌入维度")
        self._lock = threading.RLock()

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError(f"说话人嵌入模型需要 16000 Hz，收到 {sample_rate} Hz")
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            raise ValueError("不能从空音频提取嵌入")
        with self._lock:
            stream = self._extractor.create_stream()
            stream.accept_waveform(float(sample_rate), audio.tolist())
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                raise ModelError("说话人嵌入模型输入不足或模型未就绪")
            vector = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        if vector.shape != (self.dim,):
            raise ModelError(f"说话人嵌入模型输出维度异常：{vector.shape}")
        return l2_normalize(vector)


class FusedSpeakerEmbedder:
    """Combine unit embeddings so cosine gives a 3:1 weighted score."""

    def __init__(self, primary: CamPlusEmbedder, secondary: CamPlusEmbedder):
        self.primary = primary
        self.secondary = secondary
        self.dim = primary.dim + secondary.dim
        self.model_id = SPEAKER_MODEL_IDS["eres2net_wespeaker"]

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        primary = self.primary.embed(samples, sample_rate)
        secondary = self.secondary.embed(samples, sample_rate)
        return l2_normalize(np.concatenate([np.sqrt(3.0) * primary, secondary]))


SpeakerEmbedder = CamPlusEmbedder | FusedSpeakerEmbedder


def load_speaker_embedder(
    paths: ModelPaths, config: EngineConfig
) -> tuple[SpeakerEmbedder, str]:
    parts = speaker_model_components(config.embedding_model)
    path, model_id, digest = paths.speaker_model(parts[0])
    primary = CamPlusEmbedder(path, config, model_id=model_id)
    if len(parts) == 1:
        return primary, digest
    path, model_id, second_digest = paths.speaker_model(parts[1])
    fused = FusedSpeakerEmbedder(
        primary, CamPlusEmbedder(path, config, model_id=model_id)
    )
    fingerprint = hashlib.sha256(
        f"{fused.model_id}:{digest}:{second_digest}".encode()
    ).hexdigest()
    return fused, fingerprint


def extract_windows(
    embedder: SpeakerEmbedder,
    samples: np.ndarray,
    config: EngineConfig,
) -> list[EmbeddingWindow]:
    """Embed fixed-length windows to keep input geometry stable."""
    audio = normalize_level(
        samples,
        target_rms_dbfs=config.target_rms_dbfs,
        peak_ceiling_dbfs=config.peak_ceiling_dbfs,
    )
    if len(audio) == 0:
        return []
    window = round(config.embedding_window_seconds * config.sample_rate)
    hop = round(config.embedding_hop_seconds * config.sample_rate)
    if len(audio) <= window:
        starts = [0]
    else:
        starts = list(range(0, len(audio) - window + 1, hop))
        if not starts:
            starts = [0]
        last = len(audio) - window
        if starts[-1] != last:
            starts.append(last)
    windows: list[EmbeddingWindow] = []
    for start in starts:
        actual_end = min(len(audio), start + window)
        chunk = audio[start:actual_end]
        padded_end = start + window
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        vector = embedder.embed(chunk, config.sample_rate)
        weight = max(0.05, float(actual_end - start) / float(window))
        windows.append(
            EmbeddingWindow(
                start_sample=start,
                end_sample=actual_end,
                padded_end_sample=padded_end,
                embedding=vector,
                weight=weight,
            )
        )
    return windows
