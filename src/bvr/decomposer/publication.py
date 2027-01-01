"""先完成工程，再在同一文件系统上发布。已有工程要求单写者。"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp

from .._paths import (
    absolute_path,
    directory_anchor,
    io_path,
    raw_path,
    resolve_directory,
)
from ..audio import AudioInput
from ..errors import BvrError
from ..timeline import TimelineProject

_TRACK_KINDS = {
    "background": "background",
    "music": "music",
    "music.vocals": "music_vocals",
    "animal": "animal",
    "environment": "environment",
}


def track_file(track_id: str, kind: str) -> str:
    """从 BVR 轨道标识生成固定的单层路径，旧清单中的 file 不能直接用于文件操作。"""
    if isinstance(track_id, str) and (
        (
            kind == "speech"
            and re.fullmatch(r"speech\.[A-Za-z0-9][A-Za-z0-9_.-]*", track_id)
        )
        or (track_id in _TRACK_KINDS and _TRACK_KINDS[track_id] == kind)
    ):
        return f"tracks/{track_id}.wav"
    raise BvrError(f"无效的 BVR 轨道标识：{track_id}")


def _inspect(path: Path, *, directory: bool = False) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise BvrError(f"输出位置存在链接或文件类型冲突：{path}")
    return info


def _manifest_files(path: Path) -> list[str]:
    """只允许覆盖明确列入 BVR v1 原始清单的音频。字幕不能新增文件权限。"""
    message = f"不能安全覆盖旧工程，请另选输出目录：{path}"

    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("重复字段")
        return data

    try:
        data = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique
        )
    except ValueError as exc:
        raise BvrError(message) from exc
    # 旧版工具允许预先建立空的字幕占位文件。
    if path.name == "timeline.asr.json" and data == {}:
        return []
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != "bvr.timeline.v1"
        or data.get("master_file") != "master.wav"
        or not isinstance(data.get("tracks"), list)
    ):
        raise BvrError(message)
    files: list[str] = []
    for track in data["tracks"]:
        if not isinstance(track, dict):
            raise BvrError(message)
        key, kind = track.get("track_id"), track.get("kind")
        if not isinstance(key, str) or not isinstance(kind, str):
            raise BvrError(message)
        name = "master.wav" if key == kind == "master" else track_file(key, kind)
        if track.get("file") != name or name in files:
            raise BvrError(message)
        files.append(name)
    if "master.wav" not in files:
        raise BvrError(message)
    return files


def _existing_files(output: Path) -> dict[str, os.stat_result]:
    _inspect(output / "tracks", directory=True)
    files = {}
    for name in ("timeline.json", "timeline.asr.json"):
        info = _inspect(output / name)
        if info is None:
            continue
        files[name] = info
        declared = _manifest_files(output / name)
        if name == "timeline.json":
            for audio in declared:
                if (item := _inspect(output / audio)) is not None:
                    files[audio] = item
    return files


def _verify(output: Path, expected: dict[str, os.stat_result]) -> None:
    for name, source in expected.items():
        current = _inspect(output / name)
        if current is None or not os.path.samestat(source, current):
            raise BvrError(f"无法确认文件已落盘：{output / name}")


def _restore(
    output: Path,
    backup: Path,
    previous: dict[str, os.stat_result],
    incoming: dict[str, os.stat_result],
    had_tracks: bool,
) -> None:
    # 改名已生效后仍可能收到 IO 错误或中断。按事前记录的文件身份还原，
    # 不依赖 replace 的返回值，也不删除可能由其他程序创建的同名文件。
    _inspect(output / "tracks", directory=True)
    for name, staged in reversed(incoming.items()):
        current = _inspect(output / name)
        if current is not None and os.path.samestat(current, staged):
            (output / name).unlink()
    for name, original in reversed(previous.items()):
        current = _inspect(output / name)
        if current is not None and os.path.samestat(current, original):
            continue
        saved = _inspect(backup / name)
        if (
            current is not None
            or saved is None
            or not os.path.samestat(saved, original)
        ):
            raise BvrError(f"无法确认原文件或还原位置：{name}")
        (backup / name).replace(output / name)
    _verify(output, previous)
    if not had_tracks and _inspect(output / "tracks", directory=True):
        (output / "tracks").rmdir()


def _install(
    output: Path, stage: Path, previous: dict[str, os.stat_result], incoming: list[str]
) -> None:
    """逐文件切换，清单最后生效；只在明确完成或完全回滚后清掉备份。"""
    had_tracks = _inspect(output / "tracks", directory=True) is not None
    for name in previous.keys() | set(incoming) | {"timeline.asr.json"}:
        current = _inspect(output / name)
        prior = previous.get(name)
        if current is None and prior is None:
            continue
        if (
            current is None
            or prior is None
            or not os.path.samestat(current, prior)
            or (
                current.st_ctime_ns != prior.st_ctime_ns
                or current.st_mtime_ns != prior.st_mtime_ns
                or current.st_size != prior.st_size
            )
        ):
            raise BvrError(f"文件未登记或已被修改，停止覆盖：{output / name}")

    staged = {name: (stage / name).lstat() for name in incoming}
    backup = Path(mkdtemp(dir=output, prefix=".bvr-backup-"))
    cleanup = False
    try:
        (backup / "tracks").mkdir()
        if not had_tracks and (stage / "tracks").is_dir():
            (output / "tracks").mkdir()
        for name in previous:
            (output / name).replace(backup / name)
        for name in incoming:
            if _inspect(output / name) is not None:
                raise BvrError(f"发布时目标文件已被占用：{output / name}")
            (stage / name).replace(output / name)
        _verify(output, staged)
    except BaseException:
        try:
            _restore(output, backup, previous, staged, had_tracks)
        except BaseException as recovery:
            raise BvrError(
                f"工程发布失败，未还原的原文件保留在 {backup}：{recovery}"
            ) from recovery
        cleanup = True
        raise
    else:
        cleanup = True
    finally:
        if cleanup:
            try:
                shutil.rmtree(backup)
            except OSError:
                logging.getLogger(__name__).warning(
                    "未能清理旧工程备份 %s", backup, exc_info=True
                )


def _publish_new(stage: Path, output: Path) -> None:
    staged = stage.lstat()
    try:
        stage.rename(output)
    except BaseException:
        try:
            current = _inspect(output, directory=True)
            if current is not None and os.path.samestat(current, staged):
                output.rename(stage)
        except BaseException as recovery:
            raise BvrError(f"请检查新工程发布位置 {output}：{recovery}") from recovery
        raise


def _unchanged(
    path: Path,
    original: os.stat_result,
    *,
    follow: bool = False,
) -> bool:
    try:
        if follow:
            path = io_path(path)
        return os.path.samestat(original, path.stat(follow_symlinks=follow))
    except (OSError, ValueError):
        return False


def requested_output(output_dir: Path | str) -> Path:
    """在等待其他任务或执行回调前固定工作目录，保留软链接后的 ..。"""
    try:
        raw = os.fspath(output_dir)
        if not raw or "\0" in raw:
            raise ValueError("需要工程目录")
        return absolute_path(raw_path(output_dir).expanduser())
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无效的输出目录：{output_dir}") from exc


def _check_directory(path: Path, identity: os.stat_result) -> None:
    if not _unchanged(path, identity):
        raise BvrError(f"处理期间目录已更改：{path}")


def _check_parent(requested: Path, output: Path, identity: os.stat_result) -> None:
    # 分轨器允许直接更新已存在的父目录。此时 .. 所指的就是工程本身。
    terminal = requested.name == ".."
    _check_directory(output if terminal else output.parent, identity)
    if not _unchanged(
        requested if terminal else requested.parent, identity, follow=True
    ):
        raise BvrError(f"输出路径已更改：{requested}")


def prepare_output(requested: Path) -> tuple[Path, os.stat_result]:
    """按实际文件系统解析父目录，保留末级名称供调用者检查占用和断链。"""
    terminal = requested.name == ".."
    try:
        requested = absolute_path(requested)
        parent = resolve_directory(requested if terminal else requested.parent)
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        identity = parent.lstat()
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无法定位输出目录：{requested}") from exc
    output = parent if terminal else parent / requested.name
    _check_parent(requested, output, identity)
    return output, identity


def pending_empty_output(path: Path) -> Callable[[], Path]:
    """先登记空目标，推理成功后再检查并交给 publish_project 创建目录。"""
    requested = absolute_path(path)
    if not path.name or path.name == "..":
        raise ValueError("请选择有名称的工程目录")
    parent = resolve_directory(requested.parent)
    anchor, identity = directory_anchor(parent)
    target = parent / requested.name
    existing = _inspect(target, directory=True)
    if existing is not None and any(target.iterdir()):
        raise ValueError(f"请选择空的工程目录：{path}")

    def checked() -> Path:
        _check_directory(anchor, identity)
        if resolve_directory(requested.parent) != parent:
            raise BvrError(f"输出路径已更改：{requested}")
        if existing is not None:
            _check_directory(target, existing)
        elif _inspect(target, directory=True) is not None:
            raise BvrError(f"处理期间输出目录已被创建：{target}")
        return requested

    return checked


class StagedProject:
    """只登记本次独占创建的文件或刚由上一步交接的成品。"""

    def __init__(self, temporary: Path) -> None:
        self.path = temporary / "project"
        self._dirs = {temporary: temporary.lstat()}
        self._files: dict[Path, os.stat_result] = {}

    def mkdir(self, path: Path) -> None:
        path.mkdir()
        self._dirs[path] = path.lstat()

    def _check_dirs(self) -> None:
        for path, identity in self._dirs.items():
            _check_directory(path, identity)

    def reserve(self, name: str) -> Path:
        """登记在写入前完成，解码器或磁盘中途报错时也能移除自己的半成品。"""
        self._check_dirs()
        path = self.path / name
        if path.parent not in self._dirs:
            raise BvrError(f"无效的暂存位置：{path}")
        try:
            with path.open("xb") as stream:
                self._files[path] = os.fstat(stream.fileno())
        except FileExistsError as exc:
            raise BvrError(f"暂存文件重名或已被占用：{path}") from exc
        return path

    def accept(self, project: TimelineProject | None = None) -> None:
        """分轨或转写成功返回后，才接管其清单以及分轨器声明的文件。"""
        self._accept_files(
            [t.file for t in project.tracks] if project is not None else None
        )

    def accept_export(self) -> list[str]:
        """子进程完成分轨后，从原始清单中接收通过 v1 文件名校验的相对路径。"""
        self._check_dirs()
        manifest = self.path / "timeline.json"
        if _inspect(manifest) is None:
            raise BvrError("分轨完成后缺少工程清单")
        files = _manifest_files(manifest)
        self._accept_files(files)
        return files

    def _accept_files(self, files: list[str] | None) -> None:
        self._check_dirs()
        if files is not None:
            tracks = self.path / "tracks"
            info = _inspect(tracks, directory=True)
            if info is not None:
                self._dirs[tracks] = info
            names = ["timeline.json", *files]
        else:
            names = ["timeline.asr.json"]
        for name in names:
            path = self.path / name
            if path.parent not in self._dirs or path in self._files:
                raise BvrError(f"无效的暂存文件：{path}")
            state = _inspect(path)
            if state is None:
                raise BvrError(f"缺少暂存文件：{path}")
            self._files[path] = state
        self.verify()

    def verify(self) -> None:
        self._check_dirs()
        for directory in self._dirs:
            for child in directory.iterdir():
                if child not in self._dirs and child not in self._files:
                    raise BvrError(f"出现未登记的暂存文件：{child}")
        for path, identity in self._files.items():
            if not _unchanged(path, identity):
                raise BvrError(f"暂存文件已更改：{path}")

    def cleanup(self) -> None:
        # 目录已整体发布时原路径不存在。根路径被换过时也不能递归清理同名目录。
        temporary = self.path.parent
        try:
            _check_directory(temporary, self._dirs[temporary])
            if self.path in self._dirs and _unchanged(self.path, self._dirs[self.path]):
                self._check_dirs()
                for path, identity in self._files.items():
                    if _unchanged(path, identity):
                        path.unlink()
                for folder in reversed(self._dirs):
                    if folder != temporary:
                        folder.rmdir()
            temporary.rmdir()
        except (OSError, BvrError):
            logging.getLogger(__name__).warning(
                "暂存目录已更改或不可删除，跳过清理，请检查 %s", temporary
            )


@contextmanager
def stage_project(parent: Path, prefix: str) -> Iterator[StagedProject]:
    stage = StagedProject(Path(mkdtemp(dir=parent, prefix=prefix)))
    try:
        stage.mkdir(stage.path)
        yield stage
    finally:
        stage.cleanup()


def _protect_source(source: Path, previous: dict[str, os.stat_result]) -> None:
    try:
        info = io_path(source).stat()
    except (OSError, ValueError) as exc:
        raise BvrError(f"无法核对输入音频：{source}") from exc
    if any(os.path.samestat(info, original) for original in previous.values()):
        raise BvrError("输入音频属于待替换工程，请另选输出目录")


def publish_project(
    output_dir: Path | str,
    source: AudioInput,
    *,
    overwrite: bool,
    render: Callable[[StagedProject], TimelineProject],
    flat: bool = False,
) -> TimelineProject:
    if flat and overwrite:
        raise ValueError("平铺基准工程不支持覆盖")
    requested = requested_output(output_dir)
    output, parent_id = prepare_output(requested)
    existing = _inspect(output, directory=True)
    if existing is not None and not overwrite and any(output.iterdir()):
        raise BvrError(f"输出目录非空：{output}；如需覆盖请显式启用 overwrite")
    previous = _existing_files(output) if existing and overwrite else {}
    if previous and isinstance(source, Path):
        _protect_source(source, previous)

    # 现有目录可能是单独的挂载点。暂存文件和备份均在同一文件系统，不复制整段音频。
    parent = output if existing else output.parent
    with stage_project(parent, ".bvr-stage-") as staged:
        stage = staged.path
        if not flat:
            staged.mkdir(stage / "tracks")
        project = render(staged)
        _check_parent(requested, output, parent_id)
        staged.verify()
        current = _inspect(output, directory=True)
        if existing is None:
            if current is not None:
                raise BvrError(f"处理期间输出目录已被创建：{output}")
            _publish_new(stage, output)
        else:
            if current is None or not os.path.samestat(current, existing):
                raise BvrError(f"处理期间输出目录已更改：{output}")
            if not overwrite and any(p != stage.parent for p in output.iterdir()):
                raise BvrError(f"输出目录非空：{output}")
            if previous and isinstance(source, Path):
                _protect_source(source, previous)
            incoming = [track.file for track in project.tracks]
            _install(output, stage, previous, [*incoming, "timeline.json"])
        return project
