"""Lazy entry point so CLI use does not require the desktop dependencies."""

import argparse
from pathlib import Path

from ..errors import BvrError


def _cmd_gui(args: argparse.Namespace) -> int:
    try:
        from ..gui.window import run
    except ImportError as exc:
        if exc.name in {"PySide6", "sounddevice", "shiboken6"}:
            raise BvrError(
                '请先安装桌面组件：python -m pip install -e ".[gui]"'
            ) from exc
        raise
    return run(Path(args.path).expanduser() if args.path else None, args.models_dir)
