"""CLI 同目录暂存和发布。默认不覆盖已有文件，仅版本已验证的报告允许更新。"""

from __future__ import annotations

import logging
import os
import tempfile
from collections.abc import Callable
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import IO

from .._paths import absolute_path, resolve_directory


def _directory(path: Path) -> Path:
    try:
        return resolve_directory(path)
    except RuntimeError as exc:
        raise ValueError(f"无法解析输出目录：{path}") from exc


def _remove_temp(stage: Path, identity: os.stat_result) -> None:
    try:
        if os.path.samestat(stage.lstat(), identity):
            stage.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        # 发布结果由目标文件决定。清理异常不能吞掉原始错误或把成功变成失败。
        logging.getLogger(__name__).warning("无法清理输出暂存文件 %s：%s", stage, exc)


def output_paths(path: str | Path) -> tuple[Path, Path]:
    """先校验原始末段，再返回绝对路径及已绑定父目录的输出路径。"""
    if os.path.basename(path) in ("", ".", "..") or "\0" in os.fspath(path):
        raise ValueError("输出路径必须指向文件")
    try:
        source = Path(path)
        parts = source.parts
        if not source.anchor and parts and parts[0].startswith("~"):
            if len(parts) == 1:
                raise ValueError("输出路径不能仅为用户主目录")
            # Win32 会折叠用户名末尾的点和空格，拼接时盘符也可能改写目录。
            if os.name == "nt" and (
                parts[0].endswith((".", " ")) or any(":" in part for part in parts)
            ):
                raise ValueError("用户主目录输出路径无效")
            # Windows 可能将 ~用户名 推算为一个并不存在的同级目录。
            home = Path(parts[0]).expanduser()
            if (os.name == "nt" and not home.is_absolute()) or not home.is_dir():
                raise ValueError(f"用户主目录不存在或不可用：{parts[0]}")
            source = home.joinpath(*parts[1:])
        requested = absolute_path(source)
    except RuntimeError as exc:
        raise ValueError(f"无法解析输出路径：{path}") from exc
    return requested, _directory(requested.parent) / requested.name


class NewOutput:
    """保留用户指定的目录别名，发布时验证它仍指向同一个目录。"""

    def __init__(self, path: str | Path) -> None:
        self._requested, self._target = output_paths(path)
        parent = self._target.parent
        try:
            self._target.lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"输出路径已存在，请选择新文件：{path}")

        # 缺失的普通尾目录在推理成功后再创建。锚定最深的已有目录，
        # 避免同一路径在推理期间被改名后重新创建。
        self._anchor = parent
        while True:
            try:
                self._state = self._anchor.stat()
                break
            except FileNotFoundError:
                if self._anchor == self._anchor.parent:
                    raise
                self._anchor = self._anchor.parent

    def _check_parent(self) -> None:
        parent = _directory(self._requested.parent)
        if parent != self._target.parent or not os.path.samestat(
            self._anchor.lstat(), self._state
        ):
            raise ValueError(f"输出目录已更改：{self._requested.parent}")

    def write_text(self, text: str) -> None:
        """写入 UTF-8。即使检查后目标被抢占，也不替换已有内容。"""
        self._check_parent()
        parent = self._target.parent
        parent.mkdir(parents=True, exist_ok=True)
        publish_text(self._target, lambda f: f.write(text), self._check_parent)


def publish_text(
    target: Path,
    write: Callable[[IO[str]], object],
    check_parent: Callable[[], None],
    *,
    previous: os.stat_result | None = None,
) -> None:
    """发布一个独占暂存文件。更新必须是单写者，并提供已核实的旧版本。"""
    with ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, prefix=".bvr-", encoding="utf-8", delete=False
        ) as temp:
            stage = Path(temp.name)
            identity = os.fstat(temp.fileno())
            cleanup.callback(_remove_temp, stage, identity)
            write(temp.file)
            temp.flush()
            written = temp.tell()
        check_parent()
        final_stage = stage.lstat()
        if (
            not os.path.samestat(final_stage, identity)
            or final_stage.st_size != written
        ):
            raise ValueError("临时输出文件已更改，停止发布")
        if previous is not None:
            final = target.lstat()
            if (
                not os.path.samestat(previous, final)
                or previous.st_size != final.st_size
                or previous.st_mtime_ns != final.st_mtime_ns
                or previous.st_ctime_ns != final.st_ctime_ns
            ):
                raise ValueError("报告在评测期间被其他程序修改，停止覆盖")
        try:
            if previous is None:
                os.link(stage, target)
            else:
                stage.replace(target)
        except (OSError, NotImplementedError) as exc:
            # 网络文件系统可能在操作已生效后才报错。仅认可本次独占创建的实体。
            with suppress(OSError):
                if os.path.samestat(target.lstat(), identity):
                    return
            if previous is not None:
                raise ValueError(f"无法更新评测报告：{exc}") from exc
            reason = (
                f"输出路径已存在：{target}"
                if isinstance(exc, FileExistsError)
                else f"无法安全创建输出文件，请检查目录权限和硬链接支持：{exc}"
            )
            raise ValueError(reason) from exc
