"""CLI commands for enrollment, identification, verification, and calibration."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..calibration import compute_calibration
from ..errors import EnrollmentError
from ..types import AnalysisStatus, RecognitionStatus, VerificationStatus
from .common import _emit, _engine


def _cmd_enroll(args: argparse.Namespace) -> int:
    engine = _engine(args)
    result = engine.enroll(
        args.speaker,
        args.audio,
        replace=args.replace,
        display_name=args.name,
        threshold=args.threshold,
    )
    if args.json:
        _emit(result, json_mode=True)
    else:
        action = "已替换" if result.replaced else "已注册"
        print(
            f"{action}: {result.profile_id} ({result.display_name})，"
            f"{result.sample_count} 段，有效人声 {result.accepted_seconds:.2f}s，"
            f"质量 {result.quality_score:.3f}，一致性 {result.consistency:.3f}"
        )
        for warning in result.warnings:
            print(f"提示: {warning}")
    return 0


def _cmd_identify(args: argparse.Namespace) -> int:
    result = _engine(args).identify(
        args.audio, top_k=args.top_k, threshold=args.threshold
    )
    if args.json:
        _emit(result, json_mode=True)
    else:
        print(f"状态: {result.status.value} ({result.reason})")
        if result.speaker_id:
            print(
                f"最可能: {result.speaker_id} ({result.display_name}) "
                f"score={result.score:.4f} threshold={result.threshold:.4f}"
            )
        elif result.score is not None:
            print(f"最高分: {result.score:.4f} threshold={result.threshold:.4f}")
        for candidate in result.candidates:
            margin = "-" if candidate.margin is None else f"{candidate.margin:.4f}"
            print(f"  {candidate.speaker_id}: {candidate.score:.4f} margin={margin}")
        for match in result.region_matches:
            who = match.speaker_id or "unknown"
            score = "-" if match.score is None else f"{match.score:.4f}"
            print(
                f"  region {match.start_seconds:.2f}-{match.end_seconds:.2f}s: {who} {score}"
            )
    return 0 if result.status is RecognitionStatus.IDENTIFIED else 2


def _cmd_verify(args: argparse.Namespace) -> int:
    result = _engine(args).verify(args.speaker, args.audio, threshold=args.threshold)
    if args.json:
        _emit(result, json_mode=True)
    else:
        print(f"状态: {result.status.value} ({result.reason})")
        if result.score is not None:
            print(
                f"{args.speaker}: score={result.score:.4f} threshold={result.threshold:.4f} "
                f"verified={str(result.verified).lower()}"
            )
    return 0 if result.status is VerificationStatus.MATCH else 2


def _cmd_calibrate(args: argparse.Namespace) -> int:
    source = Path(args.pairs).expanduser().resolve()
    engine = _engine(args)
    cache: dict[Path, np.ndarray] = {}

    def embedding(path_text: str) -> np.ndarray:
        path = Path(path_text)
        if not path.is_absolute():
            path = (source.parent / path).resolve()
        if path not in cache:
            internal = engine._analyze_internal(path)
            if (
                internal.report.status is not AnalysisStatus.READY
                or internal.embedding is None
            ):
                raise EnrollmentError(
                    f"校准音频不可用：{path.name} ({internal.report.reason})"
                )
            cache[path] = internal.embedding
        return cache[path]

    scores: list[float] = []
    labels: list[bool] = []
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"file_a", "file_b", "same"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("校准 CSV 必须包含 file_a,file_b,same 列")
        for row in reader:
            value = str(row["same"]).strip().casefold()
            if value not in {"1", "true", "yes", "same"}:
                if value not in {"0", "false", "no", "different"}:
                    raise ValueError(f"无法解释 same 值：{row['same']!r}")
                same = False
            else:
                same = True
            scores.append(
                float(np.dot(embedding(row["file_a"]), embedding(row["file_b"])))
            )
            labels.append(same)
    report = compute_calibration(scores, labels, target_far=args.target_far)
    if args.json:
        _emit(report, json_mode=True)
    else:
        print(
            f"trials={report.pairs} positives={report.positives} negatives={report.negatives}"
        )
        print(
            f"AUC={report.auc:.4f} EER={report.eer:.2%} at threshold={report.eer_threshold:.4f}"
        )
        if report.threshold_at_target_far is not None:
            print(
                f"FAR<={report.target_far:.2%}: threshold={report.threshold_at_target_far:.4f} "
                f"TAR={report.tar_at_target_far:.2%}"
            )
    return 0
