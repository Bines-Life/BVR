"""先完成工程，再在同一文件系统上发布。已有工程要求单写者。"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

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
        if not had_tracks:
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


def _protect_source(source: Path, previous: dict[str, os.stat_result]) -> None:
    info = source.stat()
    if any(os.path.samestat(info, original) for original in previous.values()):
        raise BvrError("输入音频属于待替换工程，请另选输出目录")


def publish_project(
    output_dir: Path | str,
    source: AudioInput,
    *,
    overwrite: bool,
    render: Callable[[Path], TimelineProject],
) -> TimelineProject:
    path = Path(output_dir).expanduser().absolute()
    # 按文件系统语义处理链接父目录和 ..，保留最后一级以检查断链或链接。
    output = path.resolve() if path.name == ".." else path.parent.resolve() / path.name
    existing = _inspect(output, directory=True)
    if existing is None:
        output.parent.mkdir(parents=True, exist_ok=True)
    elif not overwrite and any(output.iterdir()):
        raise BvrError(f"输出目录非空：{output}；如需覆盖请显式启用 overwrite")
    previous = _existing_files(output) if existing and overwrite else {}
    if previous and isinstance(source, Path) and source.exists():
        _protect_source(source, previous)

    # 现有目录可能是单独的挂载点。暂存文件和备份均在同一文件系统，不复制整段音频。
    parent = output if existing else output.parent
    with TemporaryDirectory(
        dir=parent, prefix=".bvr-stage-", ignore_cleanup_errors=True
    ) as tmp:
        stage = Path(tmp) / "project"
        stage.mkdir()
        project = render(stage)
        current = _inspect(output, directory=True)
        if existing is None:
            if current is not None:
                raise BvrError(f"处理期间输出目录已被创建：{output}")
            _publish_new(stage, output)
        else:
            if current is None or not os.path.samestat(current, existing):
                raise BvrError(f"处理期间输出目录已更改：{output}")
            if not overwrite and any(p != Path(tmp) for p in output.iterdir()):
                raise BvrError(f"输出目录非空：{output}")
            if previous and isinstance(source, Path):
                _protect_source(source, previous)
            incoming = [track.file for track in project.tracks]
            _install(output, stage, previous, [*incoming, "timeline.json"])
        return project
