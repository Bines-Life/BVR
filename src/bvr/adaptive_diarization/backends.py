"""Runtime loading helpers for pyannote and speaker-embedding models."""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort
import sherpa_onnx

from ..errors import ModelError


def _create_onnx_session(model: Path, *, num_threads: int, provider: str):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(num_threads)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    normalized = provider.strip().casefold()
    provider_name = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }.get(normalized, "CPUExecutionProvider")
    available = ort.get_available_providers()
    providers = (
        [provider_name] if provider_name in available else ["CPUExecutionProvider"]
    )
    try:
        return ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=providers,
        )
    except Exception as exc:
        raise ModelError(f"无法加载说话人分段模型：{exc}") from exc


def _build_embedding_extractor(model: Path, *, num_threads: int, provider: str):
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(model),
        num_threads=int(num_threads),
        provider=provider,
        debug=False,
    )
    if not config.validate():
        raise ModelError("说话人嵌入提取器配置无效")
    try:
        return sherpa_onnx.SpeakerEmbeddingExtractor(config)
    except Exception as exc:
        raise ModelError(f"无法加载说话人嵌入模型：{exc}") from exc
