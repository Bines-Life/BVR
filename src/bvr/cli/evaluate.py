"""CLI commands for separation, speaker-trial, and diarization evaluation."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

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
)
from ..evaluation.stems import evaluate_project_stems
from ..evaluation.wsj0mix import export_wsj0mix
from ..timeline import TrackKind
from ..types import AnalysisStatus
from .common import _emit, _write_json


def _cmd_evaluate_wsj0mix(args: argparse.Namespace) -> int:
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailableError("WSJ0-Mix 需要安装 bvr[sepformer]") from exc
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        project = export_wsj0mix(
            Path(args.mixture),
            Path(args.output),
            sources=args.sources,
            checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        )
    finally:
        torch.set_num_threads(previous_threads)
    print(
        f"已导出 {args.sources} 路匿名人声，模型 {project.models[0]}，工程目录 {args.output}"
    )
    return 0


def _cmd_evaluate_stems(args: argparse.Namespace) -> int:
    report = evaluate_project_stems(
        Path(args.project), list(map(Path, args.references))
    )
    _write_json(args.out, report)
    _emit(report, json_mode=True)
    return 0


def _cmd_evaluate_separation(args: argparse.Namespace) -> int:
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
    with tempfile.TemporaryDirectory(prefix="bvr-eval-") as directory:
        root = Path(directory)

        def extract(case):
            output = root / case.case_id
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
    _write_json(args.out, payload)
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
    trials = load_trial_list(
        args.trials,
        dataset_root=args.root,
        limit=args.limit,
    )
    if engine_cls is None:
        from .. import cli as cli_package

        engine_cls = cli_package.VoiceprintEngine
    engine = engine_cls(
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
        Path(response_directory).expanduser().resolve() if response_directory else None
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
        unique_files = sorted(
            {
                path.expanduser().resolve()
                for trial in trials
                for path in (trial.left, trial.right)
            }
        )
        response_index = {
            path: index % len(room_responses) for index, path in enumerate(unique_files)
        }
    embedding_cache: dict[Path, np.ndarray | None] = {}
    unavailable: dict[Path, str] = {}
    allow_rejections = bool(getattr(args, "allow_rejections", False))

    def cached_embedding(path: Path) -> np.ndarray | None:
        resolved = path.expanduser().resolve()
        if resolved not in embedding_cache:
            source: Any = resolved
            if room_responses:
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
        unique_files = sorted(
            path.expanduser().resolve()
            for trial in trials
            for path in (trial.left, trial.right)
        )
        # Paths can repeat across trials; the cache keeps each file single-pass.
        for path in dict.fromkeys(unique_files):
            cached_embedding(path)
        usable_trials = [
            trial
            for trial in trials
            if embedding_cache[trial.left.expanduser().resolve()] is not None
            and embedding_cache[trial.right.expanduser().resolve()] is not None
        ]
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
        lambda left, right: float(
            np.dot(
                cast(np.ndarray, cached_embedding(left)),
                cast(np.ndarray, cached_embedding(right)),
            )
        ),
        p_target=args.p_target,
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
    _write_json(args.out, payload)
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
    reference = parse_rttm(args.reference)
    if args.hypothesis:
        hypothesis = parse_rttm(args.hypothesis)
    else:
        timeline = json.loads(Path(args.timeline).read_text(encoding="utf-8-sig"))
        hypothesis = timeline_to_turns(timeline)
    metrics = diarization_metrics(
        reference,
        hypothesis,
        step=args.step,
        collar=args.collar,
        ignore_overlap=args.ignore_overlap,
    )
    payload = metrics.to_dict()
    _write_json(args.out, payload)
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
