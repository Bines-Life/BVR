"""Add transcripts to a v1 project while retaining all existing timeline fields."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from ..errors import BvrError
from ..models.manifest import SENSE_VOICE_MODEL, SENSE_VOICE_REVISION
from ..timeline import TimelineClip

if TYPE_CHECKING:
    from .service import Transcriber


def _read_clips(track: dict) -> list[TimelineClip] | None:
    if "clips" not in track:
        return None
    if not isinstance(track["clips"], list):
        raise BvrError("语音轨 clips 必须是列表")
    result = []
    for clip in track["clips"]:
        if not isinstance(clip, dict):
            raise BvrError("无效的语音片段")
        start, end = clip.get("start_ms"), clip.get("end_ms")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise BvrError(f"无效的语音片段区间：{start}, {end}")
        result.append(TimelineClip(start, end))
    return result


def write_project_transcript(transcriber: Transcriber, path: Path) -> dict[str, Any]:
    manifest = path / "timeline.json" if path.is_dir() else path
    root = manifest.parent.resolve()
    timeline = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(timeline, dict)
        or timeline.get("schema_version") != "bvr.timeline.v1"
    ):
        raise BvrError("请选择 bvr.timeline.v1 工程")
    if not isinstance(timeline.get("tracks"), list):
        raise BvrError("工程缺少 tracks 列表")
    for track in timeline["tracks"]:
        if not isinstance(track, dict) or "kind" not in track:
            raise BvrError("工程轨道信息无效")
        if track["kind"] != "speech":
            continue
        track_id, file = track.get("track_id"), track.get("file")
        if (
            not isinstance(track_id, str)
            or not track_id
            or not isinstance(file, str)
            or not file
        ):
            raise BvrError("语音轨缺少 track_id 或 file")
        audio = (root / file).resolve()
        if not audio.is_relative_to(root):
            raise BvrError(f"语音轨文件位于工程目录之外：{file}")
        utterances = transcriber.transcribe(
            audio,
            track_id=track_id,
            speaker_id=track.get("speaker_id"),
            clips=_read_clips(track),
        )
        track["utterances"] = [u.to_dict() for u in utterances]
    metadata = timeline.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        raise BvrError("工程的 metadata 必须是对象")
    metadata["asr"] = {
        "model": SENSE_VOICE_MODEL.key,
        "revision": SENSE_VOICE_REVISION,
        "runtime": "sherpa-onnx",
        "language": transcriber.language,
    }
    output = root / "timeline.asr.json"
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, suffix=".tmp", delete=False
        ) as temp:
            temporary = Path(temp.name)
            json.dump(timeline, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return timeline
