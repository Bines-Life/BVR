"""绑定本地路径，保留文件系统对符号链接和 .. 的解释。"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from .errors import AudioLoadError, BvrError

_WINDOWS = os.name == "nt"


def _check_drives(path: Path) -> None:
    # 末级文件名也会在绑定父目录后重新拼接，不能让它另起一个盘符。
    if _WINDOWS and any(
        os.path.splitdrive(part)[0] for part in path.parts[1 if path.anchor else 0 :]
    ):
        raise ValueError(f"路径中有多余盘符：{path}")


def raw_path(source: Path | str) -> Path:
    """保留原始路径组件。Windows Python 3.11 的 Path(Path(...)) 会从内嵌盘符重新起算。"""
    path = source if isinstance(source, Path) else Path(source)
    _check_drives(path)
    return path


def absolute_path(path: Path) -> Path:
    """固定工作目录，保留所有 ..。Python 3.11 尚未处理其他盘符的相对路径。"""
    _check_drives(path)
    if _WINDOWS and path.drive and not path.root:
        cwd = Path(os.path.abspath(path.drive))
        if not cwd.is_absolute():
            raise ValueError(f"无法定位盘符相对路径：{path}")
        return cwd.joinpath(*path.parts[1:])
    return path.absolute()


def io_path(path: Path) -> Path:
    """在 Win32 折叠 .. 之前逐次找到实际父目录。保留末级文件名及链接。"""
    if not _WINDOWS or ".." not in path.parts:
        _check_drives(path)
        return path
    path = absolute_path(path)
    if not path.is_absolute():
        raise ValueError(f"无法确定路径根目录：{path}")
    current = Path(path.anchor)
    for name in path.parts[1:]:
        if name != "..":
            current /= name
            continue
        # 每次只解析 .. 之前的前缀，不能让一个失效的中间目录被跳过。
        before = current.stat()
        if not stat.S_ISDIR(before.st_mode):
            raise NotADirectoryError(current)
        if not os.access(current, os.X_OK):
            raise PermissionError(current)
        try:
            resolved = current.resolve(strict=True)
        except RuntimeError as exc:
            raise OSError(f"无法解析目录：{current}") from exc
        if not os.path.samestat(before, resolved.lstat()):
            raise OSError(f"解析期间目录已更改：{current}")
        current = resolved.parent
    return current


def check_parent_steps(path: Path) -> None:
    """拒绝在路径规范化时可能被折叠的不可遍历目录，如普通文件/..。"""
    if ".." in path.parts:
        for step in (path, *path.parents):
            if step.name == ".." and not step.parent.is_dir():
                raise NotADirectoryError(step.parent)


def existing_path(source: Path | str) -> tuple[Path, os.stat_result]:
    requested = raw_path(source)
    path = io_path(requested)
    check_parent_steps(path)
    # 原路径也要能实际遍历，防止不可穿过的组件藏在软链接目标中。
    original = os.stat(source if path == requested else path)
    if os.path.basename(source) in ("", ".") and not stat.S_ISDIR(original.st_mode):
        raise NotADirectoryError(source)
    physical = path.resolve(strict=True)
    if not os.path.samestat(original, physical.lstat()):
        raise BvrError(f"工程路径指向不一致：{source}")
    return physical, original


def _audio_paths(source: Path | str) -> tuple[Path, Path]:
    try:
        # Path 会去掉末尾的 / 和 /.，不能因此把无效的目录访问改成读取文件。
        if os.path.basename(source) in ("", ".", "..") or "\0" in os.fspath(source):
            raise ValueError("需要音频文件路径")
        requested = absolute_path(raw_path(source).expanduser())
        path = io_path(requested)
        check_parent_steps(path)
        # 输出父目录可能随后自动创建，不能借此让源路径中隐藏的 missing/.. 变得可达。
        if not stat.S_ISDIR(path.parent.stat().st_mode):
            raise NotADirectoryError(path.parent)
        if path.is_symlink():
            path.stat()
        return requested, path
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioLoadError(f"无效的音频路径：{source}") from exc


def audio_path(source: Path | str) -> Path:
    """固定音频的绝对路径，保留软链接名称。实际打开前再核对文件身份。"""
    return _audio_paths(source)[0]


@dataclass(frozen=True)
class AudioFile:
    """保留调用方的文件名和扩展名，同时记录所指的常规文件。"""

    requested: Path
    access: Path
    physical: Path
    _version: tuple[int, int, int, int, int]


def audio_file(source: Path | str) -> AudioFile:
    """在原生解码器打开文件前拦截无效链接、目录和命名管道。"""
    requested, access = _audio_paths(source)
    try:
        physical, state = existing_path(access)
    except (OSError, RuntimeError, ValueError, BvrError) as exc:
        raise AudioLoadError(f"音频文件不存在或无法访问：{source}") from exc
    if not stat.S_ISREG(state.st_mode):
        raise AudioLoadError(f"需要普通音频文件：{source}")
    version = (
        state.st_dev,
        state.st_ino,
        state.st_size,
        state.st_mtime_ns,
        state.st_ctime_ns,
    )
    return AudioFile(requested, access, physical, version)


def resolve_directory(root: Path) -> Path:
    """解析已存在的目录前缀，保留允许延迟创建的普通子目录。"""
    root = io_path(root)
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


def directory_anchor(parent: Path) -> tuple[Path, os.stat_result]:
    """在创建缺失的末级目录前，登记实际父路径上最深的已有目录。"""
    while True:
        try:
            return parent, parent.stat()
        except FileNotFoundError:
            if parent == parent.parent:
                raise
            parent = parent.parent
