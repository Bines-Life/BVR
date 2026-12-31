"""绑定本地路径，保留文件系统对符号链接和 .. 的解释。"""

from __future__ import annotations

import stat
from pathlib import Path


def check_parent_steps(path: Path) -> None:
    """拒绝在路径规范化时可能被折叠的不可遍历目录，如普通文件/..。"""
    if ".." in path.parts:
        for step in (path, *path.parents):
            if step.name == ".." and not step.parent.is_dir():
                raise NotADirectoryError(step.parent)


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
