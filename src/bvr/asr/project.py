"""给 v1 工程补上转写结果，同时保留原有时间轴的全部字段喵。"""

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
    """读取语音轨里的 clips 区间列表；没有该字段返回 `None`，结构非法时抛 `BvrError`。"""
    if "clips" not in track:
        return None
    if not isinstance(track["clips"], list):
        raise BvrError("语音轨 clips 必须是列表")
    result = []
    for clip in track["clips"]:
        if not isinstance(clip, dict):
            raise BvrError("无效的语音片段")
        start, end = clip.get("start_ms"), clip.get("end_ms")
        # 用 type 而不是 isinstance，bool 混进来当整数可不行喵。
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise BvrError(f"无效的语音片段区间：{start}, {end}")
        result.append(TimelineClip(start, end))
    return result


def write_project_transcript(transcriber: Transcriber, path: Path) -> dict[str, Any]:
    """对工程里所有语音轨跑转写，返回补全后的时间轴字典并原子写出 `timeline.asr.json`。"""
    manifest = path / "timeline.json" if path.is_dir() else path
    root = manifest.parent.resolve()
    timeline = json.loads(manifest.read_text(encoding="utf-8"))
    # 只认 bvr.timeline.v1，版本不对就别硬写坏文件。
    if (
        not isinstance(timeline, dict)
        or timeline.get("schema_version") != "bvr.timeline.v1"
    ):
        raise BvrError("请选择 bvr.timeline.v1 工程")
    if not isinstance(timeline.get("tracks"), list):
        raise BvrError("工程缺少 tracks 列表")
    speech_tracks = sum(
        1
        for track in timeline["tracks"]
        if isinstance(track, dict) and track.get("kind") == "speech"
    )
    tracker = getattr(transcriber, "progress_tracker", None)
    if tracker is not None:
        tracker.start("decode", detail=f"共 {speech_tracks} 条语音轨")
    speech_index = 0
    for track in timeline["tracks"]:
        if not isinstance(track, dict) or "kind" not in track:
            raise BvrError("工程轨道信息无效")
        # 非语音轨（音乐、伴奏之类）原样保留，不碰。
        if track["kind"] != "speech":
            continue
        speech_index += 1
        track_id, file = track.get("track_id"), track.get("file")
        if (
            not isinstance(track_id, str)
            or not track_id
            or not isinstance(file, str)
            or not file
        ):
            raise BvrError("语音轨缺少 track_id 或 file")
        audio = (root / file).resolve()
        # 防止 track 的 file 写成 ../ 之类的路径把工程外的文件读进来。
        if not audio.is_relative_to(root):
            raise BvrError(f"语音轨文件位于工程目录之外：{file}")

        def report(
            local: float | None,
            detail: str,
            index: int = speech_index,
            total: int = max(1, speech_tracks),
        ) -> None:
            """把单条语音轨的局部进度合并进整份工程进度喵。"""
            if tracker is None:
                return
            prefix = f"第 {index}/{total} 条语音轨"
            if local is None:
                tracker.update("decode", None, detail=f"{prefix} · {detail}")
            else:
                bounded = min(1.0, max(0.0, float(local)))
                tracker.update(
                    "decode",
                    (index - 1 + bounded) / total,
                    detail=f"{prefix} · {detail}",
                )

        if tracker is not None:
            utterances = transcriber.transcribe(
                audio,
                track_id=track_id,
                speaker_id=track.get("speaker_id"),
                clips=_read_clips(track),
                progress=report,
            )
        else:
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
        "use_itn": transcriber.use_itn,
    }
    output = root / "timeline.asr.json"
    temporary: Path | None = None
    try:
        # 先写同目录临时文件再 os.replace，写一半崩了也不会留下残破的 json。
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=root, suffix=".tmp", delete=False
        ) as temp:
            temporary = Path(temp.name)
            json.dump(timeline, temp, ensure_ascii=False, indent=2)
            temp.write("\n")
        os.replace(temporary, output)
    finally:
        # 成功替换后临时文件已不存在，missing_ok 让清理不报错。
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if tracker is not None:
        tracker.finish("decode", detail="字幕已写入")
    return timeline
