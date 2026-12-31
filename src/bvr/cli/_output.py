"""CLI 输出文件只创建一次，在写入完成后才对读者可见。"""

from __future__ import annotations

import logging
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
        requested = Path(path).expanduser().absolute()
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
            except (OSError, NotImplementedError) as exc:
                # 文件系统可能在链接已生效后才报错。只认可本次写入的普通文件，
                # 不能把指向它的另一个软链接当作成功发布。
                with suppress(OSError):
                    if os.path.samestat(self._target.lstat(), identity):
                        return
                reason = (
                    f"输出路径已存在：{self._target}"
                    if isinstance(exc, FileExistsError)
                    else f"无法安全创建输出文件，请检查目录权限和硬链接支持：{exc}"
                )
                raise ValueError(reason) from exc
