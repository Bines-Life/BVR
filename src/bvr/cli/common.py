"""CLI 共用的小工具：JSON 序列化、配置组装、引擎构造与运行时选项喵。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .._paths import audio_file
from ..config import SPEAKER_MODELS, DenoiseMode, EngineConfig
from ..engine import VoiceprintEngine
from ._output import NewOutput


def _json_default(value: Any) -> Any:
    """给 `json.dumps` 兜底的转换器，把 Enum/dataclass/Path/numpy 转成可序列化类型喵。"""
    if isinstance(value, Enum):
        return value.value
    # `is_dataclass` 对类本身也返回 True，所以要排除掉 type。
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"无法序列化 {type(value).__name__}")


def _emit(value: Any, *, json_mode: bool) -> None:
    """把结果输出到 stdout；`json_mode` 或非字符串时按 JSON 打印喵。"""
    if json_mode:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))
    elif isinstance(value, str):
        print(value)
    else:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _make_config(args: argparse.Namespace) -> EngineConfig:
    """从 argparse 命名空间拼出 `EngineConfig`，缺省字段回退到默认配置喵。"""
    defaults = EngineConfig()
    threshold = getattr(args, "threshold", None)
    top_k = getattr(args, "top_k", None)
    threads = getattr(args, "threads", None)
    options: dict[str, Any] = {
        "denoise_mode": DenoiseMode(getattr(args, "denoise", "auto")),
        "enable_denoiser": not getattr(args, "no_denoiser", False),
        "enable_semantic_filter": not getattr(args, "no_semantic", False),
        "use_full_context_embedding": not getattr(
            args, "no_full_context_embedding", False
        ),
        "auto_download": not getattr(args, "offline", False),
        "legacy_raw_context": getattr(args, "legacy_raw_context", False),
        "embedding_model": getattr(args, "embedding_model", "eres2net_base"),
        # 未显式传 `top_k`/`threads` 时沿用默认配置，别把 0 当成有效值。
        "top_k": defaults.top_k if not top_k else int(top_k),
        "num_threads": defaults.num_threads if not threads else int(threads),
    }
    # 只有命令行真的给了 `--threshold` 才覆盖，否则保留模型默认阈值。
    if threshold is not None:
        options["match_threshold"] = float(threshold)
    return EngineConfig(**options)


def _engine(args: argparse.Namespace) -> VoiceprintEngine:
    """按命令行参数构建声纹引擎，声纹库路径优先取 `--gallery`，其次 `--db` 喵。"""
    # 注册可能指定多个文件。任何一个路径无效都应在加载或下载权重前退出。
    audio = getattr(args, "audio", None)
    if audio is not None:
        for source in audio if isinstance(audio, list) else (audio,):
            audio_file(source)
    gallery = getattr(args, "gallery", None) or getattr(args, "db", None)
    return VoiceprintEngine(
        _make_config(args),
        models_dir=getattr(args, "models_dir", None),
        gallery_path=Path(gallery).expanduser() if gallery else None,
    )


def _add_context_options(parser: argparse.ArgumentParser) -> None:
    """给子命令挂上上下文嵌入相关的两个开关喵。"""
    parser.add_argument(
        "--no-full-context-embedding",
        action="store_true",
        help="禁用整段上下文嵌入，回退到逐段固定窗口（兼容 v0.3.0 声纹库）",
    )
    parser.add_argument(
        "--legacy-raw-context",
        action="store_true",
        help="使用旧版整段原声配方，兼容已有 agg2/agg3 声纹库",
    )


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    """给声纹类子命令统一挂上模型、降噪、线程等运行时选项喵。"""
    parser.add_argument("--gallery", metavar="DB", help="声纹库 SQLite 路径")
    parser.add_argument("--models-dir", metavar="DIR", help="本地模型缓存目录")
    parser.add_argument(
        "--denoise",
        choices=[item.value for item in DenoiseMode],
        default="auto",
        help="降噪策略（默认 auto：只对需要增强的人声片段启用）",
    )
    parser.add_argument(
        "--no-denoiser", action="store_true", help="不加载也不启用 GTCRN 降噪"
    )
    parser.add_argument(
        "--no-semantic", action="store_true", help="关闭音乐/动物/环境音语义过滤"
    )
    _add_context_options(parser)
    parser.add_argument("--offline", action="store_true", help="禁止自动下载模型")
    parser.add_argument(
        "--embedding-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
        help="声纹嵌入模型（默认 ERes2Net-Base；英文推荐 wespeaker_en_r34_lm）",
    )
    parser.add_argument(
        "--threads", type=int, default=None, help="ONNX Runtime CPU 线程数"
    )


def _write_json(path: NewOutput | str | None, payload: dict) -> None:
    """新建已绑定的评测报告，或在专属暂存目录中排他写入文件。"""
    if path is None:
        return
    text = (
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n"
    )
    if isinstance(path, NewOutput):
        path.write_text(text)
        return
    # ASR 评测单独处理同版本报告的更新，这里只写尚未发布的暂存文件。
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stage:
        stage.write(text)
