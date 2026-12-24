"""BVR 的命令行入口，负责组装子命令并把参数分发到各 `_cmd_*` 实现喵。

杂鱼主人只要记住：这里只是个分发壳，具体逻辑都在旁边的子模块里。
"""

from __future__ import annotations

import argparse
import sys

from ..decomposer import Decomposer, DecompositionConfig
from ..engine import VoiceprintEngine
from ..errors import BvrError
from .common import (
    _add_runtime_options,
    _emit,
    _engine,
    _json_default,
    _make_config,
    _write_json,
)
from .decompose import _cmd_decompose
from .diarize import _cmd_diarize
from .evaluate import (
    _cmd_evaluate_diarization,
    _cmd_evaluate_separation,
)
from .evaluate import _cmd_evaluate_speaker as _evaluate_speaker_command
from .models import _analysis_exit, _cmd_analyze, _cmd_models, _print_models
from .parser import build_parser
from .profiles import _cmd_profiles
from .voiceprint import _cmd_calibrate, _cmd_enroll, _cmd_identify, _cmd_verify


def _cmd_evaluate_speaker(args: argparse.Namespace) -> int:
    """运行说话人评测；这里动态读取 `cli.VoiceprintEngine`，好让测试打的补丁生效喵。"""
    return _evaluate_speaker_command(args, engine_cls=VoiceprintEngine)


def _configure_utf8_stdio() -> None:
    """尽量把 stdout/stderr 切成 UTF-8，避免中文输出在旧终端里乱码喵。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        # 有些流没有 `reconfigure`，那就跳过，别在这里炸掉。
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    """解析命令行并执行对应子命令，返回进程退出码喵。"""
    _configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    # 业务异常统一转成一行 `error: ...` 输出到 stderr，退出码固定为 1。
    try:
        return int(args.func(args))
    except (BvrError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "Decomposer",
    "DecompositionConfig",
    "VoiceprintEngine",
    "_add_runtime_options",
    "_analysis_exit",
    "_cmd_analyze",
    "_cmd_calibrate",
    "_cmd_decompose",
    "_cmd_diarize",
    "_cmd_enroll",
    "_cmd_evaluate_diarization",
    "_cmd_evaluate_separation",
    "_cmd_evaluate_speaker",
    "_cmd_identify",
    "_cmd_models",
    "_cmd_profiles",
    "_cmd_verify",
    "_emit",
    "_engine",
    "_json_default",
    "_make_config",
    "_print_models",
    "_write_json",
    "build_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
