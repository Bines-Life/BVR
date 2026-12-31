"""声纹注册、辨认、验证与阈值校准子命令的实现喵。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..calibration import _target_far, compute_calibration
from ..errors import EnrollmentError
from ..types import AnalysisStatus, RecognitionStatus, VerificationStatus
from ._trials import calibration_trials, trial_files
from .common import _emit, _engine


def _cmd_enroll(args: argparse.Namespace) -> int:
    """执行 `bvr enroll`，把若干段音频注册成声纹并打印摘要喵。"""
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
    """执行 `bvr identify`（开放集辨认）；只有 IDENTIFIED 才返回退出码 0 喵。"""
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
    # 未识别出声纹时返回 2，方便脚本按退出码区分“没匹配上”。
    return 0 if result.status is RecognitionStatus.IDENTIFIED else 2


def _cmd_verify(args: argparse.Namespace) -> int:
    """执行 `bvr verify`，判断音频是否属于指定说话人喵。"""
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
    # 验证未通过同样用退出码 2，别和程序异常混淆。
    return 0 if result.status is VerificationStatus.MATCH else 2


def _cmd_calibrate(args: argparse.Namespace) -> int:
    """执行 `bvr calibrate`：读 CSV 配对、算嵌入相似度，再用 `compute_calibration` 出报告喵。"""
    target_far = _target_far(args.target_far)
    trials = calibration_trials(args.pairs)
    files = trial_files(trials)
    engine = _engine(args)
    # 同一文件可能出现在多条配对里，用缓存避免重复分析。
    cache: dict[Path, np.ndarray] = {}

    def embedding(path: Path) -> np.ndarray:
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

    # 两个 L2 归一化嵌入的点积即为相似度。
    scores = [
        float(np.dot(embedding(files[pair.left]), embedding(files[pair.right])))
        for pair in trials
    ]
    report = compute_calibration(
        scores, (pair.same for pair in trials), target_far=target_far
    )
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
