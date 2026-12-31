"""给 v1 工程补上转写结果，同时保留原有时间轴的其他字段。"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any

import soundfile as sf

from .._paths import check_parent_steps
from ..errors import AudioLoadError, BvrError
from ..models.manifest import SENSE_VOICE_MODEL, SENSE_VOICE_REVISION
from ..timeline import TimelineClip
from .project_io import SIDECAR, check_output, publish, read_json, version

if TYPE_CHECKING:
    from .service import Transcriber


def _duration(data: dict) -> int | None:
    if "duration_ms" not in data:
        return None
    duration = data["duration_ms"]
    if type(duration) is not int or duration < 0:
        raise BvrError("工程和轨道 duration_ms 必须是非负整数")
    return duration


def _read_clips(track: dict, limit: int | None = None) -> list[TimelineClip] | None:
    """缺少 clips 时走 VAD；空列表表示此轨没有要转写的片段。"""
    if "clips" not in track:
        return None
    if not isinstance(track["clips"], list):
        raise BvrError("语音轨 clips 必须是列表")
    result = []
    for clip in track["clips"]:
        if not isinstance(clip, dict):
            raise BvrError("无效的语音片段")
        start, end = clip.get("start_ms"), clip.get("end_ms")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end
            or (limit is not None and end > limit)
        ):
            raise BvrError(f"无效的语音片段区间：{start}, {end}")
        result.append(TimelineClip(start, end))
    return result


def _existing_path(source: Path | str) -> tuple[Path, os.stat_result]:
    path = Path(source)
    check_parent_steps(path)
    # 原路径也要能实际遍历，防止不可穿过的组件藏在软链接目标中。
    original = os.stat(source)
    physical = path.resolve(strict=True)
    if not os.path.samestat(original, physical.lstat()):
        raise BvrError(f"工程路径指向不一致：{source}")
    return physical, original


def _project_root(parent: Path) -> tuple[Path, os.stat_result]:
    try:
        root, state = _existing_path(parent)
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无法定位工程目录：{parent}") from exc
    if not stat.S_ISDIR(state.st_mode):
        raise BvrError(f"无效的工程目录：{parent}")
    return root, state


def _requested_manifest(project: Path | str) -> Path:
    if isinstance(project, str) and not project:
        raise BvrError("工程路径不能为空")
    try:
        # absolute 保留软链接之后的 ..，同时固定相对路径在回调前的工作目录。
        path = Path(project).expanduser().absolute()
        if stat.S_ISDIR(path.stat().st_mode):
            return path / "timeline.json"
    except FileNotFoundError as exc:
        raise BvrError(f"找不到工程清单：{project}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无效的工程路径：{project}") from exc
    # Path 会去掉末尾的 / 和 /.，文件路径不能据此变成合法清单。
    if os.path.basename(project) in ("", "."):
        raise BvrError(f"无效的工程路径：{project}")
    return path


def _audio_path(root: Path, file: str) -> Path:
    if os.path.basename(file) in ("", "."):
        raise BvrError(f"无效的语音轨路径：{file}")
    try:
        source = root / file
        if source.name == SIDECAR and source.parent.resolve() == root:
            raise BvrError("语音轨文件与字幕路径冲突")
        try:
            audio, state = _existing_path(os.path.join(root, file))
        except FileNotFoundError as exc:
            # 二次解析只为保留越界诊断，仍需防止异常链接导致解析失败。
            if not source.resolve().is_relative_to(root):
                raise BvrError(f"语音轨文件位于工程目录之外：{file}") from exc
            raise AudioLoadError(f"找不到语音轨文件：{file}") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise BvrError(f"无效的语音轨路径：{file}") from exc
    if not audio.is_relative_to(root):
        raise BvrError(f"语音轨文件位于工程目录之外：{file}")
    if audio == root / SIDECAR:
        raise BvrError("语音轨文件与字幕路径冲突")
    if not stat.S_ISREG(state.st_mode):
        raise AudioLoadError(f"找不到语音轨文件：{file}")
    return audio


def _prepare(
    timeline: dict[str, Any], root: Path
) -> list[tuple[dict, Path, list[TimelineClip] | None, int | None]]:
    """先校验所有轨道，再开始推理；允许不同轨道引用同一份录音的不同区间。"""
    if timeline.get("schema_version") != "bvr.timeline.v1":
        raise BvrError("请选择 bvr.timeline.v1 工程")
    if not isinstance(timeline.get("tracks"), list):
        raise BvrError("工程缺少 tracks 列表")
    if not isinstance(timeline.setdefault("metadata", {}), dict):
        raise BvrError("工程的 metadata 必须是对象")
    duration = _duration(timeline)
    seen: set[str] = set()
    prepared = []
    for track in timeline["tracks"]:
        if not isinstance(track, dict) or not isinstance(track.get("kind"), str):
            raise BvrError("工程轨道信息无效")
        key = track.get("track_id")
        if "track_id" in track or track["kind"] == "speech":
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise BvrError(f"无效或重复的 track_id：{key}")
            seen.add(key)
        if track["kind"] != "speech":
            continue
        file, speaker = track.get("file"), track.get("speaker_id")
        if not isinstance(file, str) or not file.strip():
            raise BvrError("语音轨缺少 file")
        if speaker is not None and (
            not isinstance(speaker, str) or not speaker.strip()
        ):
            raise BvrError(f"无效的 speaker_id：{key}")
        audio = _audio_path(root, file)
        track_ms = _duration(track)
        if duration is not None and track_ms is not None and track_ms > duration:
            raise BvrError(f"语音轨时长超过工程：{key}")
        limit = track_ms if track_ms is not None else duration
        # 用文件头识别 WAV，手工清单不一定使用 .wav 后缀。
        try:
            info = sf.info(audio)
        except (sf.LibsndfileError, OSError, ValueError) as exc:
            if audio.suffix.lower() == ".wav":
                raise AudioLoadError(f"无法读取语音轨：{file}") from exc
            info = None  # 其他容器仍交给音频解码器处理。
        if info is not None and info.format in ("WAV", "WAVEX", "RF64"):
            measured = round(info.frames / info.samplerate * 1000)
            if (limit is not None and measured > limit + 1) or (
                track_ms is not None and abs(measured - track_ms) > 1
            ):
                raise BvrError(f"语音文件时长与声明值不符：{key}")
            limit = measured if limit is None else min(limit, measured)
        prepared.append((track, audio, _read_clips(track, limit), limit))
    return prepared


def write_project_transcript(
    transcriber: Transcriber, path: Path | str, *, write: bool = True
) -> dict[str, Any]:
    """转写工程对白轨；纯读模式只返回时间线，不访问既有字幕输出。"""
    if not isinstance(write, bool):
        raise TypeError("write 必须是布尔值")
    requested = _requested_manifest(path)
    root, root_state = _project_root(requested.parent)
    manifest = root / requested.name
    original = version(manifest)
    if original is None:
        raise BvrError(f"找不到工程清单：{manifest}")
    timeline = read_json(manifest)
    tracks = _prepare(timeline, root)
    output = root / SIDECAR
    previous = check_output(manifest, output, timeline) if write else None
    audio_versions = {audio: version(audio) for _, audio, _, _ in tracks}

    def check_audio(track: dict, audio: Path) -> None:
        # 既要检查实际解码的文件，也要防止清单中某个别名被改指另一份音频。
        if (
            _audio_path(root, track["file"]) != audio
            or version(audio) != audio_versions[audio]
        ):
            raise BvrError(f"转写期间语音文件已更改：{audio}")

    def check_manifest() -> None:
        current, state = _project_root(requested.parent)
        if current != root or not os.path.samestat(state, root_state):
            raise BvrError("转写期间工程目录已更改，请重新转写")
        if version(manifest) != original:
            raise BvrError("转写期间工程清单已更改，请重新转写")

    def check_inputs() -> None:
        check_manifest()
        for track, audio, _, _ in tracks:
            check_audio(track, audio)

    tracker = getattr(transcriber, "progress_tracker", None)
    if tracker is not None:
        tracker.start("decode", detail=f"共 {len(tracks)} 条语音轨")
    for index, (track, audio, clips, limit) in enumerate(tracks, 1):

        def report(local: float | None, detail: str, index: int = index) -> None:
            if tracker is None:
                return
            prefix = f"第 {index}/{len(tracks)} 条语音轨"
            value = None
            if local is not None:
                # 保留末尾 2% 给输入复核和字幕发布，避免整数百分比提前显示完成。
                position = index - 1 + min(1.0, max(0.0, float(local)))
                value = 0.98 * position / len(tracks)
            tracker.update("decode", value, detail=f"{prefix} · {detail}")

        check_manifest()
        check_audio(track, audio)
        utterances = transcriber.transcribe(
            audio,
            track_id=track["track_id"],
            speaker_id=track.get("speaker_id"),
            clips=clips,
            progress=report if tracker is not None else None,
        )
        rows = [u.to_dict() for u in utterances]
        if limit is not None:
            for row in rows:
                if row["end_ms"] > limit:
                    if row["end_ms"] > limit + 1 or row["start_ms"] >= limit:
                        raise BvrError(f"字幕超出轨道时长：{track['track_id']}")
                    row["end_ms"] = limit
                    for token in row["tokens"]:
                        token["time_ms"] = min(token["time_ms"], limit)
        track["utterances"] = rows
    timeline["metadata"]["asr"] = {
        "model": SENSE_VOICE_MODEL.key,
        "revision": SENSE_VOICE_REVISION,
        "runtime": "sherpa-onnx",
        "language": transcriber.language,
        "use_itn": transcriber.use_itn,
    }
    check_inputs()
    if write:
        publish(timeline, output, previous, check_inputs)
    if tracker is not None:
        try:
            tracker.finish("decode", detail="字幕已写入" if write else "工程转写完成")
        except Exception:
            # 结果已提交，终点通知失败不应让宿主误以为要重新写入。
            logging.getLogger(__name__).warning(
                "工程转写已完成，进度回调失败", exc_info=True
            )
    return timeline
