"""只读复跑本地流式 ASR，分开统计有词录音和空白对照。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from itertools import cycle
from pathlib import Path, PureWindowsPath

import numpy as np

from benchmarks.project_asr import _check_times, _checkout
from bvr._paths import existing_path
from bvr.asr import Transcriber
from bvr.asr.project_io import read_json
from bvr.errors import BvrError
from bvr.evaluation import transcript_metrics
from bvr.models.manifest import ASR_CORE_ASSETS, AUDIO_TAGGER_MODEL

_STEPS = (97, 4097, 1600, 577, 2021)
_CONTROL = (512,)
_OFFSET = 371
_LIMIT = 8 * 16000
_FIELDS = (
    "reference_units",
    "hypothesis_units",
    "substitutions",
    "deletions",
    "insertions",
    "errors",
)


def _metrics(reference, text):
    return transcript_metrics(
        {"ref": reference}, {"hyp": text}, assignment={"ref": "hyp"}
    )


def _pcm16(data):
    """只接受有且仅有一组标准 WAVE_FORMAT_PCM 格式和波形的 RIFF 文件。"""
    if (
        data[:4] != b"RIFF"
        or data[8:12] != b"WAVE"
        or int.from_bytes(data[4:8], "little") != len(data) - 8
    ):
        raise ValueError("需要完整的 RIFF/WAVE 文件")
    # wave.getsampwidth() 会把 9 至 15 有效位也报告为两个字节。
    fmt = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
    have_format = False
    pcm = None
    pos = 12
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError("WAV 块头不完整")
        name, size = struct.unpack_from("<4sI", data, pos)
        start = pos + 8
        end = start + size
        pos = end + (size % 2)
        if pos > len(data):
            raise ValueError("WAV 块被截断")
        if name == b"fmt ":
            if (
                have_format
                or size not in (16, 18)
                or data[start:end] not in (fmt, fmt + b"\0\0")
            ):
                raise ValueError("需要唯一的 16 kHz 单声道 PCM16 格式声明")
            have_format = True
        elif name == b"data":
            if not have_format or pcm is not None or not size or size % 2:
                raise ValueError("WAV 数据重复、乱序、为空或采样不完整")
            pcm = np.frombuffer(data, dtype="<i2", count=size // 2, offset=start)
    if pcm is None:
        raise ValueError("WAV 缺少波形")
    return pcm


def _load(root, item):
    name = item["audio"]
    path = Path(name)
    if (
        os.path.basename(name) in ("", ".", "..")
        or "\0" in name
        or PureWindowsPath(name).anchor
        or ":" in name
        or ".." in PureWindowsPath(name).parts
        or path.is_absolute()
    ):
        raise ValueError("需要相对路径")
    resolved, _ = existing_path(root / path)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("音频缺失或越出清单目录")
    data = resolved.read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("音频校验失败")
    return _pcm16(data)


def _corpus(manifest):
    """先核验整批样本，推理时逐条重读并对同一份字节验摘要和解码。"""
    try:
        if os.path.basename(manifest) in ("", ".", ".."):
            raise ValueError
        path, _ = existing_path(manifest)
        if not path.is_file():
            raise ValueError
        doc = read_json(path)
        rows = doc.get("cases")
        if set(doc) != {"cases"} or not isinstance(rows, list) or not rows:
            raise ValueError
        digest = hashlib.sha256(
            json.dumps(
                doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")
            ).encode()
        ).hexdigest()
    except (OSError, ValueError, BvrError, RuntimeError) as exc:
        raise ValueError("流式清单无效") from exc
    seen = set()
    for i, row in enumerate(rows):
        try:
            if (
                not isinstance(row, dict)
                or set(row) != {"reference", "sha256", "audio"}
                or not all(isinstance(v, str) for v in row.values())
            ):
                raise ValueError
            if row["reference"] and not _metrics(row["reference"], "").reference_units:
                raise ValueError
            signature = hashlib.sha256(_load(path.parent, row)).digest()
            if signature in seen:
                raise ValueError
            seen.add(signature)
        except (OSError, ValueError, RuntimeError, BvrError) as exc:
            raise ValueError(f"用例 {i} 无效或原声重复") from exc
    return path.parent, rows, digest


def _play(engine, pcm, options, steps):
    """只观察交给识别器的真实窗口。模型内部的补零与重试不另计。"""
    stream = engine.open_stream(offset_ms=_OFFSET, **options)
    windows, emitted, decoded, spans = [], [], [], []
    received = speech_ms = 0
    first = None

    def observe(decode, hard):
        if not callable(decode):
            raise TypeError("缺少流式解码回调")

        def record(samples, start):
            end = start + len(samples)
            if (
                type(start) is not int
                or not 0 <= start < end <= received
                or (windows and start < windows[-1][1])
                or len(samples) > _LIMIT
                or samples.dtype != np.float32
                or not np.array_equal(samples, pcm[start:end].astype("f") / 32768)
            ):
                raise ValueError("解码窗越界、重叠或原声不符")
            windows.append((start, end, hard))
            row = decode(samples, start)
            if row is not None:
                if (row.start_ms, row.end_ms) != (
                    _OFFSET + round(start / 16),
                    _OFFSET + round(end / 16),
                ):
                    raise ValueError("字幕与原声时钟不符")
                decoded.append(row)
            return row

        return record

    stream._decode = observe(stream._decode, False)
    stream._decode_at_limit = observe(stream._decode_at_limit, True)

    def collect(rows):
        nonlocal first, speech_ms
        duration = round(received / 16)
        activity = stream.activity
        if (
            type(activity.speech_detected) is not bool
            or type(activity.active_ms) is not int
            or type(activity.speech_ms) is not int
            or not speech_ms <= activity.speech_ms <= duration
        ):
            raise ValueError("语音活动累计时钟错误")
        if activity.speech_detected:
            # 不足 512 点仍在待拼接的尾包里，活动只能覆盖已处理的整帧。
            if (
                type(activity.started_ms) is not int
                or not _OFFSET <= activity.started_ms <= _OFFSET + duration
                or not 0 < activity.active_ms <= duration
                or activity.started_ms + activity.active_ms
                != _OFFSET + received // 512 * 32
            ):
                raise ValueError("进行中的活动越界")
        elif activity.started_ms is not None or activity.active_ms:
            raise ValueError("活动结束后仍有进行中的区间")
        speech_ms = activity.speech_ms
        for span in activity.spans:
            floor = spans[-1].end_ms if spans else _OFFSET
            if (
                type(span.start_ms) is not int
                or type(span.end_ms) is not int
                or not floor <= span.start_ms <= span.end_ms <= _OFFSET + duration
            ):
                raise ValueError("语音活动区间错序或越界")
            spans.append(span)
        if rows and first is None:
            first = received
        emitted.extend(rows)
        if len(emitted) != len(decoded) or (
            rows and decoded[-len(rows) :] != list(rows)
        ):
            raise ValueError("解码与交付数量不一致")

    for step in cycle(steps):
        if received == len(pcm):
            break
        start = received
        received = min(len(pcm), start + step)
        collect(stream.accept(pcm[start:received]))
    flush_only = first is None
    collect(stream.flush())
    if stream.activity.speech_detected or stream.flush() or emitted != decoded:
        raise ValueError("冲刷未结束或解码与交付不符")
    try:
        stream.accept(np.zeros(1, dtype=np.int16))
    except ValueError:
        pass
    else:
        raise ValueError("冲刷后仍可追加音频")
    _check_times([u.to_dict() for u in emitted], _OFFSET + round(received / 16))
    timing = {
        "first_samples": first,
        "flush_only": flush_only and first is not None,
        "first_emit_minus_last_token_ms": (
            _OFFSET + round(first / 16) - emitted[0].tokens[-1].time_ms
            if first is not None and emitted[0].tokens
            else None
        ),
    }
    return (
        emitted,
        windows,
        spans,
        speech_ms,
        stream._semantic_gate is not None,
    ), timing


def _run(engine, pcm, reference, options):
    observed, when = _play(engine, pcm, options, _STEPS)
    control, _ = _play(engine, pcm, options, _CONTROL)
    if observed != control:
        raise ValueError("不同分块的字幕、活动或解码窗口不一致")
    rows, windows, spans, speech_ms, semantic = observed
    score = _metrics(reference, " ".join(u.text for u in rows))
    return {
        **{field: getattr(score, field) for field in _FIELDS},
        **when,
        "segments": len(rows),
        "windows": len(windows),
        "decoded_samples": sum(end - start for start, end, _ in windows),
        "hard_cuts": sum(hard for _, _, hard in windows),
        "speech_ms": speech_ms,
        "spans": len(spans),
        "semantic": semantic,
    }


def _summary(rows):
    counts = {field: sum(r[field] for r in rows) for field in _FIELDS}
    units = counts["reference_units"]
    return {
        **counts,
        "recordings": len(rows),
        "error_rate": counts["errors"] / units if units else None,
        "with_text": sum(r["segments"] > 0 for r in rows),
        "with_units": sum(r["hypothesis_units"] > 0 for r in rows),
        "missed": sum(
            r["reference_units"] > 0 and not r["hypothesis_units"] for r in rows
        ),
        "no_window": sum(not r["windows"] for r in rows),
        "flush_only": sum(r["flush_only"] for r in rows),
    }


def evaluate(
    manifest: Path | str, models: Path, *, itn=False, threads=2, vad_gain=None
):
    """全部用例校验通过后才输出报告。任何时钟或数据错误都会令整批失败。"""
    if type(itn) is not bool or type(threads) is not int or not 1 <= threads < 2**31:
        raise ValueError("itn 应为布尔值，threads 应为 int32 正整数")
    profiles = {"default": {}, "onset_off": {"recover_onset": False}}
    if vad_gain is not None:
        if type(vad_gain) is not int or vad_gain not in (2, 4, 8, 16):
            raise ValueError("对照增益须为整数 2、4、8 或 16")
        profiles["gain"] = {"vad_gain": vad_gain}
    root, rows, digest = _corpus(manifest)
    engine = Transcriber(
        models_dir=models, auto_download=False, num_threads=threads, use_itn=itn
    )
    cases = []
    for i, item in enumerate(rows):
        pcm = _load(root, item)
        group = "speech" if item["reference"] else "controls"
        case = {"index": i, "samples": len(pcm), "group": group}
        for name, options in profiles.items():
            case[name] = _run(engine, pcm, item["reference"], options)
        cases.append(case)
    groups = ("speech", "controls")
    summary = {
        name: {g: _summary([c[name] for c in cases if c["group"] == g]) for g in groups}
        for name in profiles
    }
    comparisons = {}
    for name in profiles:
        if name == "default":
            continue
        delta = [
            c[name]["errors"] - c["default"]["errors"]
            for c in cases
            if c["group"] == "speech"
        ]
        comparisons[name] = {
            "better": sum(d < 0 for d in delta),
            "worse": sum(d > 0 for d in delta),
            "same": delta.count(0),
            "errors_delta": sum(delta),
        }
    return {
        "schema_version": "bvr.stream-asr.v1",
        "manifest_sha256": digest,
        "unit": "mixed",
        "checkout": _checkout(),
        "itn": itn,
        "threads": threads,
        "offset_ms": _OFFSET,
        "chunk_samples": list(_STEPS),
        "control_chunk_samples": list(_CONTROL),
        "model_pins": {m.key: m.sha256 for m in (*ASR_CORE_ASSETS, AUDIO_TAGGER_MODEL)},
        "profiles": profiles,
        "summary": summary,
        "comparisons": comparisons,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("models", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--itn", action="store_true")
    parser.add_argument("--vad-gain", type=int, choices=(2, 4, 8, 16))
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.manifest,
                args.models,
                itn=args.itn,
                threads=args.threads,
                vad_gain=args.vad_gain,
            ),
            allow_nan=False,
            indent=2,
        )
    )
