"""绑定本地模型和声纹库目录，保留文件系统对符号链接和 .. 的解释。"""

from __future__ import annotations

import stat
from pathlib import Path


def resolve_directory(root: Path) -> Path:
    """解析已存在的目录前缀，保留允许延迟创建的普通子目录。"""
    # resolve 可能消掉无法实际遍历的 file/..。先让文件系统验证目录，
    # 仅允许普通的未建子目录留给后续初始化。权重文件仍可分散挂载。
    if ".." in root.parts:
        for step in (root, *root.parents):
            if step.name == ".." and not step.parent.is_dir():
                raise NotADirectoryError(step.parent)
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
