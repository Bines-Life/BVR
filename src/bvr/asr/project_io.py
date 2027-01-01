"""工程清单读取和字幕发布。只读转写无需检查输出文件。"""

from __future__ import annotations

import errno
import json
import os
import stat
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .._paths import io_path
from ..errors import BvrError
from ..models.manifest import SENSE_VOICE_MODEL

SIDECAR = "timeline.asr.json"
Version = tuple[int, int, int, int, int]


def read_json(path: Path) -> dict[str, Any]:
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("存在重复的 JSON 字段")
        return data

    try:
        with path.open(encoding="utf-8-sig") as stream:
            payload = json.load(stream, object_pairs_hook=unique)
    except ValueError as exc:
        raise BvrError(f"无效的工程 JSON：{path}（{exc}）") from exc
    if not isinstance(payload, dict):
        raise BvrError(f"工程 JSON 必须是对象：{path}")
    return payload


def version(path: Path, *, output: bool = False) -> Version | None:
    """检查普通文件，拒绝链接、FIFO 和可能指向输入的多重链接字幕。"""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (
        not stat.S_ISREG(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        or (output and info.st_nlink != 1)
    ):
        raise BvrError(f"工程文件类型或链接不安全：{path}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _output_state(output: Path, timeline: dict[str, Any]) -> Version | None:
    state = version(output, output=True)
    # 非 speech 轨无需解码，但仍不能让字幕覆盖它们或母带。
    sources = [
        timeline.get("master_file"),
        *(t.get("file") for t in timeline["tracks"]),
    ]
    for file in sources:
        if not isinstance(file, str) or not file:
            continue
        try:
            audio = io_path(output.parent / file).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise BvrError(f"无效的轨道路径，无法排除与字幕输出冲突：{file}") from exc
        if audio == output or (state and audio.exists() and audio.samefile(output)):
            raise BvrError("字幕发布路径与工程音频冲突")
    return state


def check_output(
    manifest: Path, output: Path, timeline: dict[str, Any]
) -> Version | None:
    state = _output_state(output, timeline)
    if state is None:
        return None
    if manifest.name != SIDECAR and manifest.samefile(output):
        raise BvrError("字幕发布路径与输入清单冲突")
    # 只有显式指定已有 BVR 字幕时才允许原位重转。仅仅同名不代表可覆盖。
    old = read_json(output)
    if old == {} and manifest.name != SIDECAR:
        return state
    metadata = old.get("metadata")
    asr = metadata.get("asr") if isinstance(metadata, dict) else None
    if (
        old.get("schema_version") != "bvr.timeline.v1"
        or not isinstance(asr, dict)
        or asr.get("runtime") != "sherpa-onnx"
        or asr.get("model") != SENSE_VOICE_MODEL.key
        or not isinstance(asr.get("revision"), str)
        or not asr["revision"]
        or not isinstance(asr.get("language"), str)
        or not isinstance(asr.get("use_itn"), bool)
        or not isinstance(old.get("tracks"), list)
        or any(
            not isinstance(track, dict)
            or not isinstance(track.get("kind"), str)
            or (
                track["kind"] == "speech"
                and not isinstance(track.get("utterances"), list)
            )
            for track in old["tracks"]
        )
    ):
        raise BvrError(f"拒绝覆盖非 BVR 生成的字幕文件：{output}")
    return state


def publish(
    timeline: dict[str, Any],
    output: Path,
    previous: Version | None,
    check_inputs: Callable[[], None],
) -> None:
    """单写者发布。先在同目录完成 JSON，再复核清单和已有输出。"""
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False
        ) as temp:
            temporary = Path(temp.name)
            json.dump(timeline, temp, ensure_ascii=False, indent=2, allow_nan=False)
            temp.write("\n")
        check_inputs()
        if _output_state(output, timeline) != previous:
            raise BvrError("转写期间字幕已更改，停止写入")
        if previous is None:
            # 新建时禁止覆盖。有些可移动卷不支持硬链接，仍允许单写者改名发布。
            try:
                os.link(temporary, output)
                return
            except OSError as exc:
                if (
                    exc.errno not in (errno.ENOTSUP, errno.ENOSYS, errno.EPERM)
                    or version(output, output=True) is not None
                ):
                    raise
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
