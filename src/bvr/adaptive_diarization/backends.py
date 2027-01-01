"""pyannote 分段模型与说话人嵌入模型的运行期加载工具喵。"""

from __future__ import annotations

from pathlib import Path

import onnxruntime as ort
import sherpa_onnx

from ..errors import ModelError


def _create_onnx_session(model: Path | bytes, *, num_threads: int, provider: str):
    """按指定线程数和执行后端创建 ONNX Runtime 推理会话，返回可用的 `InferenceSession`。

    `provider` 不认识或者当前环境没装对应后端时会静默退回 CPU，哼，别指望本喵报错给你看。
    """
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(num_threads)
    options.inter_op_num_threads = 1
    # 分段模型单次激活很大，关闭 CPU 内存池避免一次推理后长期保留峰值占用喵。
    options.enable_cpu_mem_arena = False
    # 日志级别压到只报 error，推理时的 warning 太吵了喵。
    options.log_severity_level = 3
    normalized = provider.strip().casefold()
    provider_name = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }.get(normalized, "CPUExecutionProvider")
    available = ort.get_available_providers()
    # 请求的后端不可用时回退 CPU，保证至少能跑起来。
    providers = (
        [provider_name] if provider_name in available else ["CPUExecutionProvider"]
    )
    try:
        return ort.InferenceSession(
            model if isinstance(model, bytes) else str(model),
            sess_options=options,
            providers=providers,
        )
    except Exception as exc:
        raise ModelError(f"无法加载说话人分段模型：{exc}") from exc


def _build_embedding_extractor(model: Path, *, num_threads: int, provider: str):
    """构建 sherpa-onnx 的说话人嵌入提取器，配置校验不过或加载失败都抛 `ModelError`。"""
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
