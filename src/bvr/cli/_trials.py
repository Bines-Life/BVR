"""在模型初始化之前读完声纹清单并固定录音路径。"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from .._paths import AudioFile, audio_file
from ..calibration import _same_speaker
from ..errors import AudioLoadError, CalibrationError
from ..evaluation.models import SpeakerTrial
from ..evaluation.speaker import _trial_path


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


def trial_files(trials: Sequence[SpeakerTrial]) -> dict[Path, Path]:
    """原始路径保留在评测报告中。先确认每个路径可访问，再按实际文件缓存。"""
    files: dict[Path, Path] = {}
    for number, pair in enumerate(trials, 1):
        for path in (pair.left, pair.right):
            if path not in files:
                try:
                    files[path] = audio_file(path).physical
                except AudioLoadError as exc:
                    raise AudioLoadError(f"第 {number} 对录音不可用：{path}") from exc
    if len({pair.same for pair in trials}) != 2:
        raise CalibrationError("声纹配对至少需要同人和不同人两类样本")
    return files
