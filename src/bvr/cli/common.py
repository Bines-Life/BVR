"""Shared CLI serialization, configuration, and runtime helpers."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from ..config import SPEAKER_MODELS, DenoiseMode, EngineConfig
from ..engine import VoiceprintEngine


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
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
    if json_mode:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))
    elif isinstance(value, str):
        print(value)
    else:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _make_config(args: argparse.Namespace) -> EngineConfig:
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
        "top_k": defaults.top_k if not top_k else int(top_k),
        "num_threads": defaults.num_threads if not threads else int(threads),
    }
    if threshold is not None:
        options["match_threshold"] = float(threshold)
    return EngineConfig(**options)


def _engine(args: argparse.Namespace) -> VoiceprintEngine:
    gallery = getattr(args, "gallery", None) or getattr(args, "db", None)
    return VoiceprintEngine(
        _make_config(args),
        models_dir=getattr(args, "models_dir", None),
        gallery_path=Path(gallery).expanduser() if gallery else None,
    )


def _add_context_options(parser: argparse.ArgumentParser) -> None:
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


def _write_json(path: str | None, payload: dict) -> None:
    if path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
            + "\n",
            encoding="utf-8",
        )
