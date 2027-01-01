"""GUI 子命令的懒加载入口，平时用命令行不会把桌面依赖一起拖进来喵。"""

import argparse

from ..errors import BvrError


def _cmd_gui(args: argparse.Namespace) -> int:
    """启动多轨试听窗口；缺少桌面组件时给出 pip 安装提示喵。"""
    try:
        from ..gui.commands import requested_input
        from ..gui.window import run
    except ImportError as exc:
        # 只把 GUI 相关的三个依赖缺失翻译成友好提示，其他 ImportError 原样抛出。
        if exc.name in {"PySide6", "sounddevice", "shiboken6"}:
            raise BvrError(
                '请先安装桌面组件：python -m pip install -e ".[gui]"'
            ) from exc
        raise
    path = requested_input(args.path) if args.path is not None else None
    return run(path, args.models_dir)
