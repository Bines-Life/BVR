"""可信本地宿主的单线程 JSON 行示例。运行 python -m bvr.examples.stdio。"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
from dataclasses import asdict
from functools import cached_property
from typing import TYPE_CHECKING, Any, BinaryIO

import numpy as np

from .. import BVRPipeline, DecompositionConfig, PairSeparationError
from ..asr import Transcriber, TranscriptionStream
from ..asr._stream_gain import stream_vad_gain
from ..asr.service import LANGUAGES

if TYPE_CHECKING:
    from ..separation import MossFormer2Separator

_PAIR_RATE = 16_000
_PAIR_MAX_SAMPLES = 60 * _PAIR_RATE

# 跳过未知字段可能误转选区外的录音，或把多声道数据当成单声道接收。
_FIELDS = {
    "transcribe": {
        "audio",
        "encoding",
        "track_id",
        "speaker_id",
        "offset_ms",
        "quiet_vad",
        "reduce_echo",
    },
    "process": {"audio", "encoding", "output_dir", "source_name", "overwrite"},
    "transcribe_project": {"project", "write"},
    "review_uncovered_speech": {"project"},
    "transcribe_confirmed_pair": {
        "pcm",
        "sample_rate",
        "channels",
        "confirmed_overlap",
        "offset_ms",
    },
    "stream_open": {
        "stream_id",
        "track_id",
        "speaker_id",
        "offset_ms",
        "vad_threshold",
        "min_silence_ms",
        "max_speech_seconds",
        "recover_onset",
        "vad_gain",
    },
    "stream_accept": {"stream_id", "pcm"},
    "stream_flush": {"stream_id"},
    "stream_cancel": {"stream_id"},
    "shutdown": set(),
}


class _RequestError(ValueError):
    """只包含可安全返回给宿主的固定提示，不插入请求内容。"""


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise _RequestError(f"{field} 须为非空字符串")
    value.encode("utf-8")  # JSON 转义也可能带入孤立的代理字符。
    return value


def _identifier(value: object, field: str) -> int | str:
    if type(value) is int:
        return value
    if not isinstance(value, str):
        raise _RequestError(f"{field} 须为整数或非空字符串")
    return _text(value, field)


def _base64(value: object) -> bytes:
    if not isinstance(value, str):
        raise _RequestError("需要 Base64 字符串")
    try:
        return base64.b64decode(value, validate=True)
    except ValueError:
        raise _RequestError("无效的 Base64 数据") from None


def _audio(request: dict[str, Any]) -> str | bytes:
    encoding = request.get("encoding", "path")
    if encoding == "base64":
        return _base64(request.get("audio"))
    if encoding != "path":
        raise _RequestError("encoding 须为 path 或 base64")
    return _text(request.get("audio"), "audio")


def _pair_pcm(request: dict[str, Any]) -> tuple[np.ndarray, int]:
    """仅接受宿主确认的整段裸 PCM，在载入任何模型前校验。"""
    if request.get("confirmed_overlap") is not True:
        raise _RequestError("请确认录音中恰有两人且存在持续重叠")
    rate, channels = request.get("sample_rate"), request.get("channels")
    if type(rate) is not int or rate != _PAIR_RATE:
        raise _RequestError("sample_rate 须为整数 16000")
    if type(channels) is not int or channels != 1:
        raise _RequestError("channels 须为整数 1")
    offset = request.get("offset_ms", 0)
    if type(offset) is not int or offset < 0:
        raise _RequestError("offset_ms 须为非负整数")
    raw = request.get("pcm")
    if not isinstance(raw, str) or len(raw) > 4 * ((2 * _PAIR_MAX_SAMPLES + 2) // 3):
        raise _RequestError("pcm 须为不超过 60 秒的 Base64 字符串")
    data = _base64(raw)
    if len(data) % 2 or not 5120 <= len(data) // 2 <= _PAIR_MAX_SAMPLES:
        raise _RequestError("需要 320 毫秒至 60 秒的完整 PCM16LE 采样")
    if base64.b64encode(data).decode("ascii") != raw:
        raise _RequestError("pcm 须使用规范的标准 Base64")
    # 给以双精度数表示 JSON 整数的宿主留出整段时间轴。
    if offset + (len(data) // 2 + 15) // 16 > 2**53 - 1:
        raise _RequestError("整段时间戳须在安全整数范围内")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    if np.ptp(samples) == 0:
        raise PairSeparationError("录音没有变化")
    return samples, offset


class _Worker:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.streams: dict[str | int, TranscriptionStream] = {}

    @cached_property
    def asr(self) -> Transcriber:
        return Transcriber(
            models_dir=self.args.models_dir,
            language=self.args.language,
            auto_download=False,
        )

    @cached_property
    def pipeline(self) -> BVRPipeline:
        return BVRPipeline(
            DecompositionConfig(
                auto_download=False,
                min_speaker_track_seconds=self.args.min_speaker_track_seconds,
            ),
            models_dir=self.args.models_dir,
            language=self.args.language,
        )

    @cached_property
    def pair_separator(self) -> MossFormer2Separator:
        from ..separation import MossFormer2Separator

        return MossFormer2Separator(self.args.pair_model)

    def _transcribe_pair(self, request: dict[str, Any]) -> dict[str, Any]:
        if not getattr(self.args, "pair_model", None):
            raise _RequestError("启动时未指定 --pair-model")
        if self.streams:
            raise _RequestError("有尚未关闭的实时流，请使用独立进程")
        samples, offset = _pair_pcm(request)
        first, second = self.pair_separator.separate(samples, sample_rate=_PAIR_RATE)
        # 两路均完成后才向宿主交付，不把槽位当成已核实的说话人。
        tracks = []
        for i, wave in enumerate((first, second), 1):
            track = f"pair-{i}"
            rows = self.asr.transcribe(
                (wave, _PAIR_RATE), track_id=track, speaker_id=None, offset_ms=offset
            )
            tracks.append(
                {
                    "track_id": track,
                    "speaker_id": None,
                    "utterances": [row.to_dict() for row in rows],
                }
            )
        return {
            "result": {
                "candidate_only": True,
                "sample_rate": _PAIR_RATE,
                "samples": len(samples),
                "offset_ms": offset,
                "tracks": tracks,
            }
        }

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        method = request.get("method")
        if method == "transcribe_confirmed_pair":
            return self._transcribe_pair(request)
        if method == "process":
            if request.get("overwrite", False) is not False:
                raise _RequestError("process 只创建新工程")
            source = _audio(request)
            output = _text(request.get("output_dir"), "output_dir")
            name = request.get("source_name")
            if name is not None:
                name = _text(name, "source_name")
            return {"result": self.pipeline.process(source, output, source_name=name)}
        if method == "transcribe_project":
            if request.get("write", False) is not False:
                raise _RequestError("transcribe_project 仅支持只读模式")
            project = _text(request.get("project"), "project")
            return {"result": self.asr.transcribe_project(project, write=False)}
        if method == "review_uncovered_speech":
            project = _text(request.get("project"), "project")
            rows = self.asr.review_uncovered_speech(project)
            return {"result": [item.to_dict() for item in rows]}
        if method in ("transcribe", "stream_open"):
            default = "mic" if method == "stream_open" else "speech"
            track = _text(request.get("track_id", default), "track_id")
            speaker = request.get("speaker_id")
            if speaker is not None:
                speaker = _text(speaker, "speaker_id")
            offset = request.get("offset_ms", 0)
            if method == "transcribe":
                for option in ("quiet_vad", "reduce_echo"):
                    if type(request.get(option, False)) is not bool:
                        raise _RequestError(f"{option} 须为布尔值")
                source = _audio(request)
                rows = self.asr.transcribe(
                    source,
                    track_id=track,
                    speaker_id=speaker,
                    offset_ms=offset,
                    quiet_vad=request.get("quiet_vad", False),
                    reduce_echo=request.get("reduce_echo", False),
                )
                return {"result": [item.to_dict() for item in rows]}
            key = _identifier(request.get("stream_id"), "stream_id")
            if key in self.streams:
                raise _RequestError("stream_id 已打开")
            recover_onset = request.get("recover_onset", True)
            if type(recover_onset) is not bool:
                raise _RequestError("recover_onset 须为布尔值")
            try:
                gain = stream_vad_gain(request.get("vad_gain", 1))
            except ValueError as exc:
                raise _RequestError("vad_gain 须为整数 1、2、4、8 或 16") from exc
            self.streams[key] = self.asr.open_stream(
                vad_gain=gain,
                recover_onset=recover_onset,
                track_id=track,
                speaker_id=speaker,
                offset_ms=offset,
                vad_threshold=request.get("vad_threshold"),
                min_silence_ms=request.get("min_silence_ms"),
                max_speech_seconds=request.get("max_speech_seconds"),
            )
            return {"result": []}
        if method not in ("stream_accept", "stream_flush", "stream_cancel"):
            raise _RequestError("未知方法")
        key = _identifier(request.get("stream_id"), "stream_id")
        if key not in self.streams:
            raise _RequestError("流未打开或已结束")
        if method == "stream_cancel":
            del self.streams[key]
            return {"result": []}
        # 先校验整块，格式错误时可以重发。已经进入推理的块不能安全重放。
        pcm = None
        if method == "stream_accept":
            data = _base64(request.get("pcm"))
            if len(data) % 2:
                raise _RequestError("PCM 必须包含完整的 16 位采样")
            pcm = np.frombuffer(data, dtype="<i2")
        stream = self.streams[key] if pcm is not None else self.streams.pop(key)
        try:
            rows = stream.accept(pcm) if pcm is not None else stream.flush()
            activity = stream.activity
            return {
                "result": [item.to_dict() for item in rows],
                "activity": {
                    **asdict(activity),
                    "contains_speech": activity.contains_speech,
                },
            }
        except Exception as exc:  # noqa: BLE001 - 只终止本条流。
            self.streams.pop(key, None)
            raise _RequestError(
                f"推理失败，该流已关闭 ({type(exc).__name__})"
            ) from None


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _RequestError("JSON 字段重复")
    return result


def _number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise _RequestError("数值必须有限")
    return number


def _encode(response: dict[str, Any]) -> bytes:
    return (
        json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")
        + b"\n"
    )


def _reply(worker: _Worker, line: bytes) -> tuple[bytes, bool]:
    request_id = None
    try:
        request = json.loads(
            line.decode("utf-8"),
            object_pairs_hook=_object,
            parse_float=_number,
            parse_constant=_number,
        )
        if not isinstance(request, dict):
            raise _RequestError("每行须为一个 JSON 对象")
        if request.get("id") is not None:
            request_id = _identifier(request["id"], "id")
        method = _text(request.get("method"), "method")
        if method not in _FIELDS:
            raise _RequestError("未知方法")
        if request.keys() - {"id", "method"} - _FIELDS[method]:
            raise _RequestError("请求含此方法不支持的字段")
        done = method == "shutdown"
        result = {} if done else worker.call(request)
        data = _encode({"id": request_id, "ok": True, **result})
    except Exception as exc:  # noqa: BLE001 - 隔离每条请求的解析与推理故障。
        done = False
        # 文件系统和解码库的异常消息可能包含路径、整行输入或原始字节。
        error = str(exc) if isinstance(exc, _RequestError) else type(exc).__name__
        data = _encode({"id": request_id, "ok": False, "error": error})
    return data, done


def _serve(worker: _Worker, source: BinaryIO, sink: BinaryIO) -> None:
    for line in source:
        data, done = _reply(worker, line)
        # 进程可能长期等候下一条请求，及时释放上一段录音和清单。
        del line
        # 断管后直接退出，不能再向同一管道尝试写出错误消息。
        sink.write(data)
        sink.flush()
        del data
        if done:
            break


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir")
    parser.add_argument(
        "--pair-model", help="按需启用双人候选转写的本地 MossFormer2 ONNX 文件"
    )
    parser.add_argument("--language", choices=LANGUAGES, default="auto")
    parser.add_argument(
        "--min-speaker-track-seconds",
        type=float,
        default=DecompositionConfig().min_speaker_track_seconds,
    )
    args = parser.parse_args()
    if not 0 < args.min_speaker_track_seconds < math.inf:
        parser.error("--min-speaker-track-seconds 须为有限正数")
    # 保留独立的二进制协议管道。仅在进程入口重定向 fd 1，覆盖原生库的输出。
    try:
        with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as sink:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            _serve(_Worker(args), sys.stdin.buffer, sink)
    except OSError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
