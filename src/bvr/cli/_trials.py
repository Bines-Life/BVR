"""在模型初始化之前读完声纹清单并固定录音路径。"""

from __future__ import annotations

import argparse
import csv
import os
import stat
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .._paths import AudioFile, audio_file
from ..calibration import _same_speaker
from ..errors import AudioLoadError, CalibrationError
from ..evaluation.models import SpeakerTrial
from ..evaluation.speaker import _trial_path


def trial_probability(text: str) -> float:
    """端点须由参数原文明确给出，不能让舍入改变概率的有效范围。"""
    value = float(text)
    if value in (0.0, 1.0):
        try:
            exact = Decimal(text)
        except InvalidOperation as exc:
            raise argparse.ArgumentTypeError("概率指数超出范围") from exc
        if exact != int(value):
            raise argparse.ArgumentTypeError("双精度无法区分该概率与 0 或 1")
    return value


def trial_manifest(path: str | Path) -> AudioFile:
    """校准的相对路径以清单实际位置为准，评测格式以传入的后缀为准。"""
    try:
        return audio_file(path)
    except AudioLoadError as exc:
        raise ValueError(f"无法访问声纹配对清单：{path}") from exc


def calibration_trials(path: str | Path) -> list[SpeakerTrial]:
    """校准 CSV 按列名取值，允许调换顺序及增加具名列。"""
    source = trial_manifest(path).physical
    trials: list[SpeakerTrial] = []
    number = 1
    try:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            names = {name.strip().casefold() for name in header}
            if "" in names or len(names) != len(header):
                raise ValueError("列名不能为空或重复")
            required = ("file_a", "file_b", "same")
            if not set(required).issubset(header):
                raise ValueError("必须包含 file_a、file_b 和 same 列")
            left, right, label = map(header.index, required)
            while True:
                number = reader.line_num + 1
                row = next(reader, None)
                if row is None:
                    break
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError("记录列数与表头不符")
                if row == header:
                    raise ValueError("表头不能重复")
                trials.append(
                    SpeakerTrial(
                        left=_trial_path(row[left], source.parent),
                        right=_trial_path(row[right], source.parent),
                        same=_same_speaker(row[label]),
                    )
                )
    except (ValueError, csv.Error, CalibrationError) as exc:
        raise ValueError(f"校准 CSV 第 {number} 行格式无效（{exc}）") from exc
    return trials


def _check_readable(recording: AudioFile) -> None:
    # stat 不能保证文件可读。只探测普通文件，不让被替换的命名管道阻塞校验。
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(recording.physical, flags)
    try:
        state = os.fstat(fd)
        if (
            not stat.S_ISREG(state.st_mode)
            or not os.path.samestat(state, recording.physical.lstat())
            or audio_file(recording.requested) != recording
        ):
            raise AudioLoadError("录音在检查期间被替换")
    finally:
        os.close(fd)


def trial_files(trials: Sequence[SpeakerTrial]) -> dict[Path, Path]:
    """原始路径保留在评测报告中。先确认每个路径可访问，再按实际文件缓存。"""
    files: dict[Path, Path] = {}
    checked: set[Path] = set()
    for number, pair in enumerate(trials, 1):
        for path in (pair.left, pair.right):
            if path not in files:
                try:
                    recording = audio_file(path)
                    if recording.physical not in checked:
                        _check_readable(recording)
                        checked.add(recording.physical)
                    files[path] = recording.physical
                except (AudioLoadError, OSError) as exc:
                    raise AudioLoadError(f"第 {number} 对录音不可用：{path}") from exc
    if len({pair.same for pair in trials}) != 2:
        raise CalibrationError("声纹配对至少需要同人和不同人两类样本")
    return files
