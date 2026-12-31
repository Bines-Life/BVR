"""绑定本地路径，保留文件系统对符号链接和 .. 的解释。"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from .errors import AudioLoadError, BvrError


def check_parent_steps(path: Path) -> None:
    """拒绝在路径规范化时可能被折叠的不可遍历目录，如普通文件/..。"""
    if ".." in path.parts:
        for step in (path, *path.parents):
            if step.name == ".." and not step.parent.is_dir():
                raise NotADirectoryError(step.parent)


def existing_path(source: Path | str) -> tuple[Path, os.stat_result]:
    path = Path(source)
    check_parent_steps(path)
    # 原路径也要能实际遍历，防止不可穿过的组件藏在软链接目标中。
    original = os.stat(source)
    physical = path.resolve(strict=True)
    if not os.path.samestat(original, physical.lstat()):
        raise BvrError(f"工程路径指向不一致：{source}")
    return physical, original


def audio_path(source: Path | str) -> Path:
    """固定音频的绝对路径，保留软链接名称。实际打开前再核对文件身份。"""
    try:
        # Path 会去掉末尾的 / 和 /.，不能因此把无效的目录访问改成读取文件。
        if os.path.basename(source) in ("", ".", "..") or "\0" in os.fspath(source):
            raise ValueError("需要音频文件路径")
        path = Path(source).expanduser().absolute()
        check_parent_steps(path)
        # 输出父目录可能随后自动创建，不能借此让源路径中隐藏的 missing/.. 变得可达。
        if not stat.S_ISDIR(path.parent.stat().st_mode):
            raise NotADirectoryError(path.parent)
        if path.is_symlink():
            path.stat()
        return path
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioLoadError(f"无效的音频路径：{source}") from exc


def resolve_directory(root: Path) -> Path:
    """解析已存在的目录前缀，保留允许延迟创建的普通子目录。"""
    check_parent_steps(root)
    missing = []
    while True:
        try:
            if not stat.S_ISDIR(root.stat().st_mode):
                raise NotADirectoryError(root)
            break
        except FileNotFoundError:
            if root.name in ("", "..") or root.is_symlink():
                raise
            missing.append(root.name)
            root = root.parent
    return root.resolve(strict=True).joinpath(*reversed(missing))
