"""CLI 输出文件只创建一次，在写入完成后才对读者可见。"""

from __future__ import annotations

import os
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path

from .._paths import resolve_directory


def _directory(path: Path) -> Path:
    try:
        return resolve_directory(path)
    except RuntimeError as exc:
        raise ValueError(f"无法解析输出目录：{path}") from exc


def _remove_temp(stage: Path, identity: os.stat_result) -> None:
    with suppress(FileNotFoundError):
        if os.path.samestat(stage.lstat(), identity):
            stage.unlink()


class NewOutput:
    """保留用户指定的目录别名，发布时验证它仍指向同一个目录。"""

    def __init__(self, path: str | Path) -> None:
        if os.path.basename(path) in ("", ".", "..") or "\0" in os.fspath(path):
            raise ValueError("输出路径必须指向新文件")
        try:
            self._requested = Path(path).expanduser().absolute()
        except RuntimeError as exc:
            raise ValueError(f"无法解析输出路径：{path}") from exc
        parent = _directory(self._requested.parent)
        self._target = parent / self._requested.name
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
        with ExitStack() as cleanup:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=parent, prefix=".bvr-", encoding="utf-8", delete=False
            ) as temp:
                stage = Path(temp.name)
                identity = os.fstat(temp.fileno())
                cleanup.callback(_remove_temp, stage, identity)
                temp.write(text)
            self._check_parent()
            if not os.path.samestat(stage.lstat(), identity):
                raise ValueError("临时输出文件已更改，停止发布")
            try:
                os.link(stage, self._target)
            except FileExistsError as exc:
                raise ValueError(f"输出路径已存在：{self._target}") from exc
            except (OSError, NotImplementedError) as exc:
                raise ValueError(
                    f"无法安全创建输出文件，请检查目录权限和硬链接支持：{exc}"
                ) from exc
