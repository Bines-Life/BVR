"""按整条说话人轨做最优或指定的一一匹配，统计字、词或混合单位的转写错误。"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, TypeGuard

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..errors import BvrError


@dataclass(frozen=True)
class TranscriptMatch:
    reference_id: str | None
    track_id: str | None
    reference_units: int
    hypothesis_units: int
    substitutions: int
    deletions: int
    insertions: int


@dataclass(frozen=True)
class TranscriptMetrics:
    unit: str
    reference_units: int
    hypothesis_units: int
    substitutions: int
    deletions: int
    insertions: int
    errors: int
    error_rate: float | None
    matches: tuple[TranscriptMatch, ...]
    assignment_mode: Literal["optimal", "fixed"] = field(
        default="optimal", kw_only=True
    )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        # 默认报告沿用原 v1 的字段集合；指定配对时显式标出计分方式。
        if self.assignment_mode == "optimal":
            result.pop("assignment_mode")
        result["matches"] = list(result["matches"])
        return {"schema_version": "bvr.asr-metrics.v1", **result}


def _string(value: object) -> TypeGuard[str]:
    """ID 要写进 JSON，文本交由 unicodedata 处理，均需真实的字符串。"""
    return issubclass(type(value), str)


def _track_id(value: object) -> str:
    if not _string(value) or not str.strip(value):
        raise ValueError("轨道或参考 ID 必须为非空字符串")
    value = str.__str__(value)
    value.encode("utf-8")
    return value


def transcript_tracks(payload: dict[str, Any]) -> dict[str, str]:
    """从工程字幕或 transcribe --json 读取每轨文本，保留有轨但识别为空的情况。"""
    if not isinstance(payload, dict):
        raise BvrError("转写结果必须是 JSON 对象")
    groups: dict[str, list[tuple[int, str]]] = {}

    def add(rows: object, parent: str | None = None) -> None:
        if not isinstance(rows, list):
            raise BvrError("缺少 utterances 列表，请先运行 bvr transcribe")
        for row in rows:
            if not isinstance(row, dict):
                raise BvrError("无效的 utterance")
            track_id = _track_id(row.get("track_id", parent))
            if parent is not None and track_id != parent:
                raise BvrError("字幕 track_id 与所属语音轨不符")
            start, text = row.get("start_ms"), row.get("text")
            if type(start) is not int or start < 0 or not _string(text):
                raise BvrError("字幕需要非负整数 start_ms 和字符串 text")
            if "end_ms" in row and (
                type(row["end_ms"]) is not int or row["end_ms"] <= start
            ):
                raise BvrError("字幕 end_ms 必须是大于 start_ms 的整数")
            groups.setdefault(track_id, []).append((start, text))

    if "tracks" in payload or "schema_version" in payload:
        if payload.get("schema_version") != "bvr.timeline.v1" or not isinstance(
            payload.get("tracks"), list
        ):
            raise BvrError("请选择 bvr.timeline.v1 转写结果")
        if "utterances" in payload:
            raise BvrError("转写结果不能同时含有顶层 tracks 和 utterances")
        for track in payload["tracks"]:
            if not isinstance(track, dict) or not isinstance(track.get("kind"), str):
                raise BvrError("工程轨道信息无效")
            if track["kind"] != "speech":
                continue
            track_id = _track_id(track.get("track_id"))
            if track_id in groups:
                raise BvrError(f"语音轨 track_id 重复：{track_id}")
            groups[track_id] = []
            add(track.get("utterances"), track_id)
    else:
        add(payload.get("utterances"))
    return {
        key: " ".join(text for _, text in sorted(rows, key=lambda r: r[0]))
        for key, rows in groups.items()
    }


def _units(text: str, unit: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    if unit == "char":
        return [c for c in text if c.isalnum()]
    # mixed 沿用 benchmarks/bvr_dialogue_46/score.py 的切分规则。
    result: list[str] = []
    word: list[str] = []
    for i, c in enumerate(text):
        single = (
            unit == "mixed"
            and c.isalnum()
            and unicodedata.name(c, "").startswith(
                ("CJK ", "HIRAGANA ", "KATAKANA ", "HANGUL ")
            )
        )
        apostrophe = (
            c == "'"
            and 0 < i < len(text) - 1
            and text[i - 1].isalnum()
            and text[i + 1].isalnum()
        )
        if not single and (c.isalnum() or apostrophe):
            word.append(c)
        else:
            if word:
                result.append("".join(word))
                word.clear()
            if single:
                result.append(c)
    if word:
        result.append("".join(word))
    return result


def _edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """返回最短编辑路径的替换、删除、插入数。等长路径优先选替换较少的一条。"""
    n, m = len(reference), len(hypothesis)
    if reference == hypothesis:
        return 0, 0, 0
    if not n or not m:
        return 0, n, m
    # 用短序列做列，滚动行只需线性空间。对调两序列不影响编辑距离与替换数。
    rows, columns = (reference, hypothesis) if n >= m else (hypothesis, reference)
    ids = {token: i for i, token in enumerate(set(columns))}
    tokens = np.array([ids[token] for token in columns], dtype=np.int64)
    # 代价 = 编辑次数 * stride + 替换数，替换数最多为较短序列的长度。
    stride = len(columns) + 1
    offsets = np.arange(stride, dtype=np.int64) * stride
    previous = offsets.copy()
    current = np.empty_like(previous)
    for i, token in enumerate(rows, 1):
        current[0] = i * stride
        current[1:] = np.minimum(
            previous[1:] + stride,
            previous[:-1] + (tokens != ids.get(token, -1)) * (stride + 1),
        )
        # 上面已算删除与对角转移。插入可以从任意 k <= j 连走 j-k 步，
        # 故取 min(current[k] - k*stride) 的前缀最小值，再加回 j*stride。
        np.minimum.accumulate(current - offsets, out=current)
        current += offsets
        previous, current = current, previous
    errors, substitutions = divmod(int(previous[-1]), stride)
    # D + I = errors - S，D - I = n - m。
    deletions = (errors - substitutions + n - m) // 2
    return substitutions, deletions, errors - substitutions - deletions


_Prepared = list[tuple[str, list[str]]]
_Edits = dict[tuple[int, int], tuple[int, int, int]]


def _optimal_pairs(refs: _Prepared, hyps: _Prepared) -> tuple[dict[int, int], _Edits]:
    # 以全部漏轨、全部多轨为基准，每次匹配只计相对这两项罚分的差值。
    # 等价于补空轨后求方阵最小费用，无需为轨数悬殊的录音分配大量虚拟轨。
    costs = np.empty((len(refs), len(hyps)), dtype=np.int64)
    # 全局同分也优先选择替换最少的方案，避免输入键顺序改变 S/D/I。
    stride = 1 + min(sum(len(x) for _, x in refs), sum(len(x) for _, x in hyps))
    counts = {}
    for i, (_, left) in enumerate(refs):
        for j, (_, right) in enumerate(hyps):
            counts[i, j] = _edit_counts(left, right)
            delta = sum(counts[i, j]) - len(left) - len(right)
            costs[i, j] = delta * stride + counts[i, j][0]
    rows, cols = linear_sum_assignment(costs)
    assignment = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    return assignment, counts


def _fixed_pairs(
    refs: _Prepared, hyps: _Prepared, assignment: Mapping[str, str]
) -> tuple[dict[int, int], _Edits]:
    if not issubclass(type(assignment), Mapping):
        raise ValueError("assignment 必须是参考 ID 到转写轨 ID 的映射")  # noqa: TRY004
    people = {name: i for i, (name, _) in enumerate(refs)}
    tracks = {name: i for i, (name, _) in enumerate(hyps)}
    pairs: dict[int, int] = {}
    used: set[int] = set()
    for person, track in assignment.items():
        person, track = _track_id(person), _track_id(track)
        if person not in people or track not in tracks:
            raise ValueError("assignment 中的参考 ID 或转写轨 ID 不存在")
        i, j = people[person], tracks[track]
        if i in pairs or j in used:
            raise ValueError("assignment 必须是一一对应的配对")
        pairs[i] = j
        used.add(j)
    # 先验证整份映射，再仅计算已配对文本的编辑距离。
    counts = {(i, j): _edit_counts(refs[i][1], hyps[j][1]) for i, j in pairs.items()}
    return pairs, counts


def transcript_metrics(
    reference: Mapping[str, str],
    hypothesis: Mapping[str, str],
    *,
    unit: str = "mixed",
    assignment: Mapping[str, str] | None = None,
) -> TranscriptMetrics:
    """按人和轨的完整文本计算编辑数。空参考的错误率为 None。

    默认求全局最优配对。assignment 显式指定参考 ID 到转写 track_id 的
    一一关系。映射外的参考与转写分别按删除、插入计，空映射也不补配。
    """
    if not _string(unit) or str.__str__(unit) not in ("mixed", "char", "word"):
        raise ValueError("unit 必须是 mixed、char 或 word")

    unit = str.__str__(unit)

    def prepare(texts: Mapping[str, str]) -> _Prepared:
        if not issubclass(type(texts), Mapping):
            raise ValueError("需要从 ID 到文本字符串的映射")  # noqa: TRY004
        result: _Prepared = []
        seen: set[str] = set()
        for name, text in texts.items():
            key = _track_id(name)
            if key in seen:
                raise ValueError("参考或转写轨 ID 重复")
            if not _string(text):
                raise ValueError("需要从 ID 到文本字符串的映射")
            seen.add(key)
            result.append((key, _units(str.__str__(text), unit)))
        return result

    refs, hyps = prepare(reference), prepare(hypothesis)
    pairs, counts = (
        _optimal_pairs(refs, hyps)
        if assignment is None
        else _fixed_pairs(refs, hyps, assignment)
    )
    used = set(pairs.values())
    matches: list[TranscriptMatch] = []
    for i, (name, left) in enumerate(refs):
        n = len(left)
        if i in pairs:
            j = pairs[i]
            track_id, right = hyps[j]
            matches.append(
                TranscriptMatch(name, track_id, n, len(right), *counts[i, j])
            )
        else:
            matches.append(TranscriptMatch(name, None, n, 0, 0, n, 0))
    for j, (track_id, right) in enumerate(hyps):
        if j not in used:
            matches.append(
                TranscriptMatch(None, track_id, 0, len(right), 0, 0, len(right))
            )
    total = sum(row.reference_units for row in matches)
    substitutions = sum(row.substitutions for row in matches)
    deletions = sum(row.deletions for row in matches)
    insertions = sum(row.insertions for row in matches)
    errors = substitutions + deletions + insertions
    return TranscriptMetrics(
        unit,
        total,
        sum(row.hypothesis_units for row in matches),
        substitutions,
        deletions,
        insertions,
        errors,
        errors / total if total else None,
        tuple(matches),
        assignment_mode="optimal" if assignment is None else "fixed",
    )
