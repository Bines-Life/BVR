"""说话人 embedding 提取与定长窗口聚合喵。"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

from .audio import normalization_parameters
from .config import _MAX_SPEECH_SECONDS, EngineConfig
from .errors import ModelError
from .models import SPEAKER_MODEL_IDS, ModelPaths, speaker_model_components


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """把向量 L2 归一化成单位长度，零向量或非有限向量直接报错喵。"""
    array = np.asarray(vector, dtype=np.float32)
    # 模长用 float64 算：合法的模型输出可能很大，平方和在 float32 里会溢出。
    norm = float(np.linalg.norm(array.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("无法归一化零向量或非有限向量")
    return np.ascontiguousarray(array.astype(np.float64) / norm, dtype=np.float32)


def weighted_aggregate(
    embeddings: list[np.ndarray], weights: list[float]
) -> np.ndarray:
    """按权重对多个单位 embedding 求加权和，再归一化输出喵。

    非正或非有限的权重会被跳过；若没有任何有效权重则抛 ``ValueError``。
    """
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
    """计算每个向量到其余所有向量的平均余弦相似度，线性时间喵。

    不足两个向量时返回全 1 的数组；结果会裁剪到 [-1, 1]。
    """
    if len(embeddings) < 2:
        return np.ones(len(embeddings), dtype=np.float64)
    unit = np.stack([l2_normalize(item) for item in embeddings]).astype(np.float64)
    # 先和所有向量的和做点积，再减去每个向量自己的自点积，省掉 O(n^2) 矩阵。
    others = unit @ unit.sum(axis=0) - np.einsum("ij,ij->i", unit, unit)
    return np.clip(others / (len(unit) - 1), -1.0, 1.0)


def mean_pairwise_cosine(embeddings: list[np.ndarray]) -> float:
    """所有向量两两余弦相似度的总体均值；不足两个向量时返回 1.0喵。"""
    if len(embeddings) < 2:
        return 1.0
    return float(np.mean(mean_cosines_to_others(embeddings)))


@dataclass(frozen=True)
class EmbeddingWindow:
    """一个定长 embedding 窗口及其在原始采样点上的起止位置喵。

    ``padded_end_sample`` 是补零后的名义结束位置，``end_sample`` 是真实音频结束；
    ``weight`` 按有效长度占窗长比例给出，用于聚合时降权边缘残缺窗口。
    """

    start_sample: int
    end_sample: int
    padded_end_sample: int
    embedding: np.ndarray
    weight: float


class CamPlusEmbedder:
    """用 sherpa-onnx 提取器产出单位长度说话人 embedding 喵。"""

    def __init__(
        self,
        model_path: Path | str,
        config: EngineConfig,
        *,
        model_id: str | None = None,
    ):
        """加载 ONNX 声纹模型并校验配置，持有可重入锁保护推理喵。"""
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
        # 同一 extractor 实例不保证线程安全，用 RLock 串行化 create/compute。
        self._lock = threading.RLock()

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """对单声道 float32 音频提取单位长度 embedding，形状为 ``(dim,)``喵。"""
        if sample_rate != 16000:
            raise ValueError(f"说话人嵌入模型需要 16000 Hz，收到 {sample_rate} Hz")
        audio = np.ascontiguousarray(samples, dtype=np.float32)
        if len(audio) == 0:
            raise ValueError("不能从空音频提取嵌入")
        with self._lock:
            stream = self._extractor.create_stream()
            # sherpa-onnx 直接接收 float32 numpy 数组，省掉整段 Python list 副本喵。
            stream.accept_waveform(float(sample_rate), audio)
            stream.input_finished()
            if not self._extractor.is_ready(stream):
                raise ModelError("说话人嵌入模型输入不足或模型未就绪")
            vector = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        # 维度对不上说明模型文件或输出有问题，宁可报错也别让脏向量进声纹库。
        if vector.shape != (self.dim,):
            raise ModelError(f"说话人嵌入模型输出维度异常：{vector.shape}")
        return l2_normalize(vector)


class FusedSpeakerEmbedder:
    """把两个单位 embedding 拼接，使余弦相似度等价于 3:1 加权得分喵。"""

    def __init__(self, primary: CamPlusEmbedder, secondary: CamPlusEmbedder):
        """记录主/副两个 embedder，输出维度为两者之和喵。"""
        self.primary = primary
        self.secondary = secondary
        self.dim = primary.dim + secondary.dim
        self.model_id = SPEAKER_MODEL_IDS["eres2net_wespeaker"]

    def embed(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """主向量乘 ``sqrt(3)`` 后与副向量拼接并归一化喵。

        拼接后做点积，主模型贡献 3 份、副模型贡献 1 份权重，对应默认阈值
        ``(3 * 0.525 + 0.42) / 4`` 的由来。
        """
        primary = self.primary.embed(samples, sample_rate)
        secondary = self.secondary.embed(samples, sample_rate)
        return l2_normalize(np.concatenate([np.sqrt(3.0) * primary, secondary]))


# 对外暴露的统一 embedding 接口类型别名。
SpeakerEmbedder = CamPlusEmbedder | FusedSpeakerEmbedder


def load_speaker_embedder(
    paths: ModelPaths, config: EngineConfig
) -> tuple[SpeakerEmbedder, str]:
    """按配置里的模型名加载单模型或融合 embedder，并返回权重指纹喵。

    副本模型会分别取出两个权重文件；融合时指纹是两个 SHA-256 再加模型名
    再哈希一次，用来标识整套权重组合。
    """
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
    """先整体归一化电平，再按定长窗口滑动提取 embedding喵。

    固定窗长是为了让输入尺寸稳定；尾部不足一窗的补零，并降低其聚合权重。
    音频为空时返回空列表。
    """
    audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if len(audio) == 0:
        return []
    window = round(config.embedding_window_seconds * config.sample_rate)
    hop = round(config.embedding_hop_seconds * config.sample_rate)
    # 真实长录音仍可按长窗提取。补零最多允许一个完整的最长 VAD 段，
    # 避免很短的片段按错误的配置分配数 GiB 静音或改变已有配方。
    if window - len(audio) > _MAX_SPEECH_SECONDS * config.sample_rate:
        raise ValueError("embedding_window_seconds 要求补零超过 60 秒")
    mean, gain, silent = normalization_parameters(
        audio,
        target_rms_dbfs=config.target_rms_dbfs,
        peak_ceiling_dbfs=config.peak_ceiling_dbfs,
    )
    if len(audio) <= window:
        # 不足一窗也要给一个从 0 开始的窗口，后面会补零。
        starts = [0]
    else:
        starts = list(range(0, len(audio) - window + 1, hop))
        if not starts:
            starts = [0]
        # 末尾对齐一窗，避免最后一段音频完全没有被覆盖。
        last = len(audio) - window
        if starts[-1] != last:
            starts.append(last)
    windows: list[EmbeddingWindow] = []
    for start in starts:
        actual_end = min(len(audio), start + window)
        # 归一化参数来自整段音频，但只在当前窗口上落地，避免长音频整段副本喵。
        chunk = (
            np.asarray(audio[start:actual_end], dtype=np.float64) - mean
        ).astype(np.float32)
        if silent:
            chunk.fill(0.0)
        else:
            np.multiply(chunk, gain, out=chunk)
            np.clip(chunk, -1.0, 1.0, out=chunk)
        padded_end = start + window
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        vector = embedder.embed(chunk, config.sample_rate)
        # 权重下限 0.05，防止极短窗口权重趋近 0 或数值上消失。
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
