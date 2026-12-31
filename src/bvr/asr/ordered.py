"""将已定稿的句子放回同一条时间轴。"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from operator import attrgetter, index
from typing import Any

from ..audio import _integer
from ..errors import BvrError
from ..timeline import TimedToken, Utterance
from .project import _duration


def _text(value: object, name: str, *, allow_blank: bool = False) -> str:
    if not isinstance(value, str):
        raise BvrError(f"{name} 必须是字符串")
    # 保留原文，同时避免把可变的 str 子类或 JSON 中的孤立代理码传给宿主。
    try:
        text = str.__str__(value)
        text.encode("utf-8")
    except (TypeError, UnicodeEncodeError) as exc:
        raise BvrError(f"{name} 须为有效的 UTF-8 文本") from exc
    if not allow_blank and not text.strip():
        raise BvrError(f"{name} 不能为空")
    return text


def _millis(value: Any, name: str) -> int:
    try:
        point = index(value) if _integer(value) else -1
    except TypeError as exc:
        raise BvrError(f"{name} 必须是整数毫秒") from exc
    if point < 0:
        raise BvrError(f"{name} 必须是非负整数毫秒")
    return point


def _tokens(values: object, start: int, end: int) -> tuple[TimedToken, ...]:
    if not isinstance(values, (tuple, list)):
        raise BvrError("tokens 必须是列表或元组")
    result = []
    last = start
    for item in values:
        if isinstance(item, TimedToken):
            item = vars(item)
        if not isinstance(item, dict):
            raise BvrError("字幕 token 格式无效")
        text = _text(item.get("text"), "token.text", allow_blank=True)
        # 空格和标点也是模型输出的一部分，多个 token 可落在同一时刻。
        point = _millis(item.get("time_ms"), "time_ms")
        if not last <= point <= end:
            raise BvrError("token 时间倒退或超出字幕区间")
        result.append(TimedToken(text, point))
        last = point
    return tuple(result)


def _row(
    row: dict[str, Any],
    track_id: str | None = None,
    speaker_id: str | None = None,
    limit: int | None = None,
) -> Utterance:
    track = _text(row.get("track_id", track_id), "track_id")
    speaker = row.get("speaker_id", speaker_id)
    if speaker is not None:
        speaker = _text(speaker, "speaker_id")
        if speaker_id is not None and speaker != speaker_id:
            raise BvrError("字幕 speaker_id 与所属语音轨不一致")
    if track_id is not None and track != track_id:
        raise BvrError("字幕 track_id 与所属语音轨不一致")
    start = _millis(row.get("start_ms"), "start_ms")
    end = _millis(row.get("end_ms"), "end_ms")
    if end <= start or (limit is not None and end > limit):
        raise BvrError("字幕结束时间须晚于开始时间，且不能超过轨道时长")
    language = row.get("language")
    if language is not None:
        language = _text(language, "language")
    return Utterance(
        track,
        speaker,
        start,
        end,
        _text(row.get("text"), "text"),
        language,
        _tokens(row.get("tokens", ()), start, end),
    )


def _rows(
    data: dict[str, Any],
    track: str | None = None,
    speaker: str | None = None,
    limit: int | None = None,
) -> Iterator[Utterance]:
    items = data.get("utterances")
    if not isinstance(items, list):
        raise BvrError("缺少 utterances 列表，请先转写音频或工程")
    for item in items:
        if not isinstance(item, dict):
            raise BvrError("字幕必须是对象")
        yield _row(item, track, speaker, limit)


def _project(data: dict[str, Any]) -> Iterator[Utterance]:
    tracks = data.get("tracks")
    if (
        _text(data.get("schema_version"), "schema_version") != "bvr.timeline.v1"
        or not isinstance(tracks, list)
        or "utterances" in data
    ):
        raise BvrError("需要 bvr.timeline.v1 工程转写结果，不能同时提供顶层 utterances")
    duration = _duration(data)
    seen: set[str] = set()
    has_speech = False
    for track in tracks:
        if not isinstance(track, dict):
            raise BvrError("工程轨道必须是对象")
        kind = _text(track.get("kind"), "kind")
        if kind != "speech" and "track_id" not in track:
            continue
        key = _text(track.get("track_id"), "track_id")
        if key in seen:
            raise BvrError("工程 track_id 重复")
        seen.add(key)
        if kind != "speech":
            continue
        has_speech = True
        speaker = track.get("speaker_id")
        if speaker is not None:
            speaker = _text(speaker, "speaker_id")
        limit = _duration(track)
        if limit is None:
            limit = duration
        elif duration is not None and limit > duration:
            raise BvrError("语音轨时长超过工程时长")
        yield from _rows(track, key, speaker, limit)
    if not has_speech:
        # 没有语音轨就没有 utterances 可检查，须区分已转写的静音和原始工程。
        metadata = data.get("metadata")
        asr = metadata.get("asr") if isinstance(metadata, dict) else None
        model = asr.get("model") if isinstance(asr, dict) else None
        if model is None:
            raise BvrError("工程没有转写记录，请先转写工程")
        _text(model, "metadata.asr.model")


def ordered_utterances(
    result: dict[str, Any] | Sequence[Utterance],
) -> tuple[Utterance, ...]:
    """按开始时间稳定排序工程、单文件 JSON 或多路已定稿字幕。

    同时开始时保持输入顺序（工程先按轨道顺序，再按轨内原顺序）。
    保留重叠、重复和原有时间偏移。只读取内存中的结果，不访问音频或模型。
    缺失转写结果、轨道归属冲突或时标无效时抛出 BvrError。
    """
    if isinstance(result, dict):
        project = "tracks" in result or "schema_version" in result
        rows = list(_project(result) if project else _rows(result))
    else:
        if not isinstance(result, Sequence) or isinstance(
            result, (str, bytes, bytearray, memoryview)
        ):
            raise BvrError("需要工程或单文件转写结果，或 Utterance 序列")
        rows = []
        for item in result:
            if not isinstance(item, Utterance):
                raise BvrError("定稿字幕序列只能包含 Utterance")
            rows.append(_row(vars(item)))
    rows.sort(key=attrgetter("start_ms"))
    return tuple(rows)
