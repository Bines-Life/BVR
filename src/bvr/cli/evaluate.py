"""评测类子命令：分离、声纹 trial 与说话人日志（DER/JER）的可复现评测喵。"""

from __future__ import annotations

import argparse
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

from .._paths import existing_path, io_path, raw_path
from ..audio import load_audio, normalize_level
from ..config import EngineConfig
from ..decomposer import Decomposer, DecompositionConfig
from ..engine import VoiceprintEngine
from ..errors import EnrollmentError, ModelUnavailableError
from ..evaluation import (
    apply_room_response,
    diarization_metrics,
    discover_room_responses,
    evaluate_separation,
    evaluate_speaker_trials,
    librimix_manifest,
    load_room_response,
    load_separation_manifest,
    load_trial_list,
    parse_rttm,
    timeline_to_turns,
    transcript_metrics,
    transcript_tracks,
)
from ..evaluation.speaker import _prior
from ..evaluation.stems import evaluate_project_stems
from ..evaluation.wsj0mix import export_wsj0mix
from ..timeline import TrackKind
from ..types import AnalysisStatus
from ._output import NewOutput, output_paths, publish_text
from ._trials import trial_files, trial_manifest
from .common import _emit, _write_json


def _cmd_evaluate_wsj0mix(args: argparse.Namespace) -> int:
    """执行 `evaluate wsj0mix`，用固定人数的 WSJ0-Mix 基准导出匿名分轨喵。"""
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailableError("WSJ0-Mix 需要安装 bvr[sepformer]") from exc
    previous_threads = torch.get_num_threads()
    try:
        # 基准导出期间强制单线程，保证不同机器上结果可复现。
        torch.set_num_threads(1)
        project = export_wsj0mix(
            Path(args.mixture),
            Path(args.output),
            sources=args.sources,
            checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        )
    finally:
        # 无论成功失败都把线程数恢复，别影响同进程里的后续任务。
        torch.set_num_threads(previous_threads)
    print(
        f"已导出 {args.sources} 路匿名人声，模型 {project.models[0]}，工程目录 {args.output}"
    )
    return 0


def _cmd_evaluate_stems(args: argparse.Namespace) -> int:
    """执行 `evaluate stems`，拿对齐干声参考检查已有工程的分轨喵。"""
    output_file = NewOutput(args.out) if args.out is not None else None
    report = evaluate_project_stems(
        Path(args.project), list(map(Path, args.references))
    )
    _write_json(output_file, report)
    _emit(report, json_mode=True)
    return 0


def _cmd_evaluate_separation(args: argparse.Namespace) -> int:
    """执行 `evaluate separation`，在 Libri2Mix 风格清单上跑分解并统计 SI-SDR/PESQ 等指标喵。"""
    output_file = NewOutput(args.out) if args.out is not None else None
    if args.manifest:
        cases = load_separation_manifest(args.manifest, limit=args.limit)
    else:
        cases = librimix_manifest(
            args.librimix_root,
            subset=args.subset,
            mode=args.mode,
            limit=args.limit,
        )
    reference_counts = {len(case.references) for case in cases}
    max_references = max(reference_counts)
    # 所有 case 的参考路数一致时直接告诉分解器确切人数，否则传 -1 自动估计。
    config = DecompositionConfig(
        num_threads=args.threads or 2,
        auto_download=not args.offline,
        num_speakers=max_references if len(reference_counts) == 1 else -1,
        max_speakers=max_references,
        enable_diarization=False,
        enable_target_extraction=True,
        enable_blind_speaker_discovery=True,
        enable_music_separation=False,
        enable_event_tracks=False,
    )
    decomposer = Decomposer(config, models_dir=args.models_dir)

    def extract(case):
        # 清单中的标识只随结果返回。按条创建并回收临时工程，避免重名冲突
        # 或把绝对路径、上级目录当作实际输出路径。
        with tempfile.TemporaryDirectory(prefix="bvr-eval-") as directory:
            output = Path(directory) / "project"
            project = decomposer.decompose(case.mixture, output)
            return [
                sf.read(output / track.file, dtype="float32", always_2d=True)[0].mean(
                    axis=1
                )
                for track in project.tracks
                if track.kind is TrackKind.SPEECH
            ]

    report = evaluate_separation(
        cases,
        extract,
        compute_audio_metrics=not args.no_audio_metrics,
    )
    payload = report.to_dict()
    _write_json(output_file, payload)
    if args.json:
        _emit(payload, json_mode=True)
    else:
        print(
            f"cases={len(report.cases)} SI-SDR={report.mean_si_sdr:.2f} dB "
            f"baseline={report.mean_baseline_si_sdr:.2f} dB "
            f"SI-SDRi={report.mean_si_sdri:+.2f} dB"
        )
        if report.mean_pesq is not None:
            print(f"PESQ={report.mean_pesq:.3f}")
        if report.mean_stoi is not None:
            print(f"STOI={report.mean_stoi:.3f}")
        if report.mean_cross_talk_db is not None:
            print(
                f"cross-talk={report.mean_cross_talk_db:.2f} dB "
                f"worst={report.worst_cross_talk_db:.2f} dB"
            )
    return 0


def _cmd_evaluate_speaker(
    args: argparse.Namespace,
    *,
    engine_cls: type[VoiceprintEngine] | None = None,
) -> int:
    """执行 `evaluate speaker`：在 trial 列表上算 EER/minDCF，可选施加 RIR 与覆盖率统计喵。"""
    output_file = NewOutput(args.out) if args.out is not None else None
    p_target = _prior(args.p_target)
    trials = load_trial_list(
        trial_manifest(args.trials).access,
        dataset_root=args.root,
        limit=args.limit,
    )
    files = trial_files(trials)
    if engine_cls is None:
        from .. import cli as cli_package

        engine_cls = cli_package.VoiceprintEngine
    engine = engine_cls(
        # 评测线程数缺省用 2，线程太多反而让指标波动。
        EngineConfig(
            auto_download=not args.offline,
            num_threads=args.threads or 2,
            embedding_model=args.embedding_model,
            use_full_context_embedding=not args.no_full_context_embedding,
            legacy_raw_context=args.legacy_raw_context,
        ),
        models_dir=args.models_dir,
    )
    response_directory = getattr(args, "room_responses", None)
    response_root = (
        io_path(raw_path(response_directory).expanduser()).resolve()
        if response_directory
        else None
    )
    room_responses = (
        tuple(
            load_room_response(path, sample_rate=engine.config.sample_rate)
            for path in discover_room_responses(response_root)
        )
        if response_root is not None
        else ()
    )
    response_index: dict[Path, int] = {}
    if room_responses:
        # 把所有 trial 涉及的唯一文件排序后轮流分配 RIR，保证可复现。
        unique_files = sorted(set(files.values()))
        response_index = {
            path: index % len(room_responses) for index, path in enumerate(unique_files)
        }
    embedding_cache: dict[Path, np.ndarray | None] = {}
    unavailable: dict[Path, str] = {}
    allow_rejections = bool(getattr(args, "allow_rejections", False))

    def cached_embedding(resolved: Path) -> np.ndarray | None:
        """按文件缓存 embedding；启用 RIR 时先过完整 BVR 增强链路再取嵌入喵。"""
        if resolved not in embedding_cache:
            source: Any = resolved
            if room_responses:
                # 干声先叠对应的 RIR 并重做电平归一化，再交给引擎内部链路。
                dry = load_audio(
                    resolved, target_rate=engine.config.sample_rate
                ).samples
                wet = apply_room_response(dry, room_responses[response_index[resolved]])
                source = (
                    normalize_level(
                        wet,
                        target_rms_dbfs=engine.config.target_rms_dbfs,
                        peak_ceiling_dbfs=engine.config.peak_ceiling_dbfs,
                    ),
                    engine.config.sample_rate,
                )
            internal = engine._analyze_internal(source)
            # 门控未通过时：允许拒绝就记进 `unavailable` 返回 None，否则整轮报错。
            if (
                internal.report.status is not AnalysisStatus.READY
                or internal.embedding is None
            ):
                if allow_rejections:
                    unavailable[resolved] = internal.report.reason
                    embedding_cache[resolved] = None
                    return None
                raise EnrollmentError(
                    f"trial 音频不可用：{resolved.name} ({internal.report.reason})"
                )
            embedding_cache[resolved] = internal.embedding
        return embedding_cache[resolved]

    usable_trials = trials
    coverage: dict[str, Any] | None = None
    if allow_rejections:
        for path in sorted(set(files.values())):
            cached_embedding(path)
        # 只要左右任一侧被门控拒绝，这条 trial 就不参与打分。
        usable_trials = [
            trial
            for trial in trials
            if embedding_cache[files[trial.left]] is not None
            and embedding_cache[files[trial.right]] is not None
        ]
        # 覆盖率报告：记录文件/trial 口径的通过数与每条被拒原因。
        coverage = {
            "files_total": len(embedding_cache),
            "files_scored": sum(
                value is not None for value in embedding_cache.values()
            ),
            "files_rejected": len(unavailable),
            "trials_total": len(trials),
            "trials_scored": len(usable_trials),
            "trial_coverage": (len(usable_trials) / len(trials) if trials else 0.0),
            "rejected": [
                {"file": str(path), "reason": reason}
                for path, reason in unavailable.items()
            ],
        }
        if not usable_trials:
            raise EnrollmentError("所有 trial 均因门控拒绝而无法评测")

    report = evaluate_speaker_trials(
        usable_trials,
        # 相似度用单位化向量的点积；缓存里存的就是归一化后的 embedding。
        lambda left, right: float(
            np.dot(
                cast(np.ndarray, cached_embedding(files[left])),
                cast(np.ndarray, cached_embedding(files[right])),
            )
        ),
        p_target=p_target,
    )
    payload = report.to_dict()
    if coverage is not None:
        payload["coverage"] = coverage
    if room_responses and response_root is not None:
        payload["room_responses"] = {
            "directory": str(response_root),
            "count": len(room_responses),
            "assignment": "sorted_unique_files_round_robin",
        }
    _write_json(output_file, payload)
    if args.json:
        _emit(payload, json_mode=True)
    else:
        print(
            f"trials={report.pairs} positives={report.positives} negatives={report.negatives}"
        )
        print(
            f"AUC={report.auc:.4f} EER={report.eer:.2%} "
            f"EER-threshold={report.eer_threshold:.4f}"
        )
        print(
            f"minDCF(p={report.p_target:g})={report.min_dcf:.4f} "
            f"threshold={report.min_dcf_threshold:.4f}"
        )
        if room_responses:
            print(f"room-responses={len(room_responses)} (full BVR pipeline)")
        if coverage is not None:
            print(
                f"coverage: files={coverage['files_scored']}/{coverage['files_total']} "
                f"trials={coverage['trials_scored']}/{coverage['trials_total']}"
            )
    return 0


def _cmd_evaluate_diarization(args: argparse.Namespace) -> int:
    """执行 `evaluate diarization`，用参考 RTTM 对比系统 RTTM 或 timeline.json 算 DER/JER 喵。"""
    output_file = NewOutput(args.out) if args.out is not None else None
    reference = parse_rttm(args.reference)
    if args.hypothesis:
        hypothesis = parse_rttm(args.hypothesis)
    else:
        # 没有提供系统 RTTM 时，从 `bvr decompose` 的 timeline.json 还原话轮。
        timeline = json.loads(
            io_path(raw_path(args.timeline)).read_text(encoding="utf-8-sig")
        )
        hypothesis = timeline_to_turns(timeline)
    metrics = diarization_metrics(
        reference,
        hypothesis,
        step=args.step,
        collar=args.collar,
        ignore_overlap=args.ignore_overlap,
    )
    payload = metrics.to_dict()
    _write_json(output_file, payload)
    if args.json:
        _emit(payload, json_mode=True)
    else:
        print(
            f"DER={metrics.der:.2%} JER={metrics.jer:.2%} "
            f"miss={metrics.miss_rate:.2%} FA={metrics.false_alarm_rate:.2%} "
            f"confusion={metrics.confusion_rate:.2%}"
        )
        print(
            f"speakers={metrics.reference_speaker_count}->"
            f"{metrics.hypothesis_speaker_count} "
            f"exact={str(metrics.speaker_count_exact).lower()} "
            f"purity={metrics.track_purity:.2%} "
            f"completeness={metrics.track_completeness:.2%}"
        )
    return 0


def _asr_input_path(value: str, *, project: bool = False) -> Path:
    """仅接收普通 JSON 文件。假说还可传工程目录，保留链接和 .. 的语义。"""
    if not value:
        raise ValueError("评测输入路径不能为空")
    try:
        path, state = existing_path(raw_path(value).expanduser())
        if project and stat.S_ISDIR(state.st_mode):
            path, state = existing_path(path / "timeline.asr.json")
        elif os.path.basename(value) in ("", ".", ".."):
            # Path 会丢掉 / 和 /.，文件后追加这些尾段不能据此变成合法输入。
            raise ValueError("评测输入不是文件路径")
    except RuntimeError as exc:
        raise ValueError(f"无法解析评测输入路径：{value}") from exc
    if not stat.S_ISREG(state.st_mode):
        raise ValueError("评测输入必须是普通文件")
    return path


def _cmd_evaluate_asr(args: argparse.Namespace) -> int:
    """直接评测已导出的字幕，避免重新推理影响对照实验。"""
    reference = _asr_input_path(args.reference)
    hypothesis = _asr_input_path(args.hypothesis, project=True)

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("评测输入 JSON 含有重复键")
        return result

    def read_input(path: Path) -> Any:
        try:
            with path.open(encoding="utf-8-sig") as stream:
                return json.load(stream, object_pairs_hook=unique)
        except RecursionError as exc:
            raise ValueError("评测输入 JSON 嵌套过深") from exc

    refs = read_input(reference)
    transcript = read_input(hypothesis)
    sources = [reference, hypothesis]
    assignment = None
    if args.assignment is not None:
        path = _asr_input_path(args.assignment)
        assignment = read_input(path)
        if not isinstance(assignment, dict):
            raise ValueError("配对文件必须是参考 ID 到转写轨 ID 的 JSON 对象")
        sources.append(path)
    metrics = transcript_metrics(
        refs, transcript_tracks(transcript), unit=args.unit, assignment=assignment
    )
    payload = metrics.to_dict()
    if args.out is not None:
        requested, target = output_paths(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        # 只允许原子替换旧评测报告。即使从别处链接到字幕，也不能覆盖工程文件。
        try:
            existing = target.lstat()
        except FileNotFoundError:
            existing = None
        if existing is not None:
            message = "评测报告不能覆盖输入、链接或其他类型的文件"
            if (
                target.is_symlink()
                or not target.is_file()
                or any(target.samefile(path) for path in sources)
            ):
                raise ValueError(message)
            try:
                with target.open(encoding="utf-8-sig") as previous:
                    if previous.read(1) != "{":
                        raise ValueError(message)
                    previous.seek(0)
                    saved = json.load(previous, object_pairs_hook=unique)
            except (ValueError, RecursionError) as exc:
                raise ValueError(message) from exc
            # 只有指定配对的 v1 报告带有 assignment_mode，原版字段不变。
            if (
                saved.get("schema_version") != payload["schema_version"]
                or saved.keys() - {"assignment_mode"}
                != payload.keys() - {"assignment_mode"}
                or ("assignment_mode" in saved and saved["assignment_mode"] != "fixed")
            ):
                raise ValueError(message)

        parent = target.parent.stat()

        def check_parent() -> None:
            if output_paths(requested)[1] != target or not target.parent.samefile(
                io_path(requested.parent)
            ):
                raise ValueError("输出目录已更改，停止发布")
            if not os.path.samestat(target.parent.lstat(), parent):
                raise ValueError("输出目录已更改，停止发布")

        publish_text(
            target,
            lambda stream: _write_json(stream, payload),
            check_parent,
            previous=existing,
        )
    if args.json:
        _emit(payload, json_mode=True)
    else:
        rate = "N/A" if metrics.error_rate is None else f"{metrics.error_rate:.2%}"
        print(
            ("assignment=fixed " if metrics.assignment_mode == "fixed" else "")
            + f"unit={metrics.unit} error_rate={rate} errors={metrics.errors} "
            f"S={metrics.substitutions} D={metrics.deletions} "
            f"I={metrics.insertions} N={metrics.reference_units}"
        )
    return 0
