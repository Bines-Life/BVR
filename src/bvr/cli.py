"""Command-line interface for BVR."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

import numpy as np
import soundfile as sf

from . import __version__
from .audio import load_audio, normalize_level
from .calibration import compute_calibration
from .config import SPEAKER_MODELS, DenoiseMode, EngineConfig
from .decomposer import Decomposer, DecompositionConfig
from .engine import VoiceprintEngine
from .errors import BvrError, EnrollmentError
from .evaluation import (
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
from .models import ensure_models, model_status
from .separation import SherpaDiarizer
from .speaker_clustering import SPEAKER_COUNT_MODES
from .timeline import TrackKind
from .types import AnalysisStatus, RecognitionStatus, VerificationStatus


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"无法序列化 {type(value).__name__}")


def _emit(value: Any, *, json_mode: bool) -> None:
    if json_mode:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))
    elif isinstance(value, str):
        print(value)
    else:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _make_config(args: argparse.Namespace) -> EngineConfig:
    defaults = EngineConfig()
    threshold = getattr(args, "threshold", None)
    top_k = getattr(args, "top_k", None)
    threads = getattr(args, "threads", None)
    options: dict[str, Any] = {
        "denoise_mode": DenoiseMode(getattr(args, "denoise", "auto")),
        "enable_denoiser": not getattr(args, "no_denoiser", False),
        "enable_semantic_filter": not getattr(args, "no_semantic", False),
        "use_full_context_embedding": not getattr(
            args, "no_full_context_embedding", False
        ),
        "auto_download": not getattr(args, "offline", False),
        "embedding_model": getattr(args, "embedding_model", "eres2net_base"),
        "top_k": defaults.top_k if not top_k else int(top_k),
        "num_threads": defaults.num_threads if not threads else int(threads),
    }
    if threshold is not None:
        options["match_threshold"] = float(threshold)
    return EngineConfig(**options)


def _engine(args: argparse.Namespace) -> VoiceprintEngine:
    gallery = getattr(args, "gallery", None) or getattr(args, "db", None)
    return VoiceprintEngine(
        _make_config(args),
        models_dir=getattr(args, "models_dir", None),
        gallery_path=Path(gallery).expanduser() if gallery else None,
    )


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gallery", metavar="DB", help="声纹库 SQLite 路径")
    parser.add_argument("--models-dir", metavar="DIR", help="本地模型缓存目录")
    parser.add_argument(
        "--denoise",
        choices=[item.value for item in DenoiseMode],
        default="auto",
        help="降噪策略（默认 auto：只对需要增强的人声片段启用）",
    )
    parser.add_argument(
        "--no-denoiser", action="store_true", help="不加载也不启用 GTCRN 降噪"
    )
    parser.add_argument(
        "--no-semantic", action="store_true", help="关闭音乐/动物/环境音语义过滤"
    )
    parser.add_argument(
        "--no-full-context-embedding",
        action="store_true",
        help="禁用整段上下文嵌入，回退到逐段固定窗口（兼容 v0.3.0 声纹库）",
    )
    parser.add_argument("--offline", action="store_true", help="禁止自动下载模型")
    parser.add_argument(
        "--embedding-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
        help="声纹嵌入模型（默认 ERes2Net-Base；英文推荐 wespeaker_en_r34_lm）",
    )
    parser.add_argument(
        "--threads", type=int, default=None, help="ONNX Runtime CPU 线程数"
    )


def _print_models(rows: list[dict]) -> None:
    for row in rows:
        state = (
            "valid" if row["valid"] else ("invalid" if row["present"] else "missing")
        )
        print(
            f"{row['key']:24s} {state:8s} {row['size'] / 1024 / 1024:6.1f} MiB  {row['path']}"
        )


def _cmd_models(args: argparse.Namespace) -> int:
    if args.models_command == "status":
        rows = model_status(args.models_dir)
        if args.json:
            _emit(rows, json_mode=True)
        else:
            _print_models(rows)
        return 0
    print("正在校验并按需下载模型…", file=sys.stderr)
    paths = ensure_models(
        args.models_dir,
        include_denoiser=not args.no_denoiser,
        include_semantic=not args.no_semantic,
        include_diarization=not args.voiceprint_only,
        include_target_extraction=not args.voiceprint_only,
        include_blind_separation=not args.voiceprint_only,
        include_music_separation=not args.voiceprint_only,
        include_eres2net=True,
        include_wespeaker_en=True,
        download=True,
    )
    rows = model_status(args.models_dir)
    if args.json:
        _emit({"paths": asdict(paths), "models": rows}, json_mode=True)
    else:
        _print_models(rows)
    return 0


def _analysis_exit(report) -> int:
    return 0 if report.status is AnalysisStatus.READY else 2


def _cmd_analyze(args: argparse.Namespace) -> int:
    report = _engine(args).analyze(args.audio)
    if args.json:
        _emit(report, json_mode=True)
    else:
        print(f"状态: {report.status.value} ({report.reason})")
        print(
            f"时长: {report.duration_seconds:.2f}s，有效人声: {report.speech_seconds:.2f}s"
        )
        print(f"质量: {report.quality.score:.3f}，语音占比: {report.speech_ratio:.2%}")
        for region in report.regions:
            decision = "accepted" if region.accepted else "rejected"
            enhanced = " +denoised" if region.denoised else ""
            print(
                f"  {region.start_seconds:6.2f}-{region.end_seconds:6.2f}s "
                f"{decision}{enhanced} speech={region.final_speech_probability:.3f} "
                f"noise={region.residual_interference_probability:.3f}"
            )
        for warning in report.warnings:
            print(f"提示: {warning}")
    return _analysis_exit(report)


def _cmd_decompose(args: argparse.Namespace) -> int:
    config = DecompositionConfig(
        num_threads=args.threads or 2,
        auto_download=not args.offline,
        num_speakers=args.num_speakers,
        max_speakers=args.max_speakers,
        cluster_threshold=args.cluster_threshold,
        speaker_count_mode=args.speaker_count_mode,
        min_speaker_eigengap=args.min_speaker_eigengap,
        diarization_boundary_padding_seconds=args.diarization_boundary_padding,
        music_first_speaker_similarity=args.music_first_speaker_similarity,
        enable_diarization=not args.no_diarization,
        enable_target_extraction=not args.no_target_extraction,
        enable_blind_speaker_separation=not args.no_blind_separation,
        continuous_sepformer_stems=args.continuous_sepformer_stems,
        enable_blind_speaker_discovery=not args.no_blind_speakers,
        enable_music_separation=not args.no_music,
        enable_event_tracks=not args.no_events,
        voiceprint_model=args.voiceprint_model,
        diarization_embedding=args.diarization_embedding,
        use_full_context_embedding=not args.no_full_context_embedding,
        enforce_extraction_consistency=not args.no_extraction_consistency,
        enable_crosstalk_gating=not args.no_crosstalk_gating,
        overwrite=args.overwrite,
    )
    decomposer = Decomposer(
        config,
        models_dir=args.models_dir,
        gallery_path=args.gallery,
    )
    project = decomposer.decompose(args.audio, args.out)
    if args.json:
        _emit(project.to_dict(), json_mode=True)
        return 0
    speech_tracks = [
        track for track in project.tracks if track.kind is TrackKind.SPEECH
    ]
    background_tracks = [
        track
        for track in project.tracks
        if track.kind
        in {
            TrackKind.BACKGROUND,
            TrackKind.MUSIC,
            TrackKind.MUSIC_VOCALS,
            TrackKind.ANIMAL,
            TrackKind.ENVIRONMENT,
        }
    ]
    print(f"已生成时间线项目：{Path(args.out).expanduser()}")
    print(f"时长：{project.duration_ms / 1000:.2f}s，采样率：{project.sample_rate} Hz")
    print(f"语音轨道：{len(speech_tracks)}，背景/事件轨道：{len(background_tracks)}")
    for track in project.tracks:
        print(f"  {track.track_id:22s} {track.kind.value:14s} {track.file}")
    for warning in project.warnings:
        print(f"提示: {warning}")
    return 0


def _write_json(path: str | None, payload: dict) -> None:
    if path:
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
            + "\n",
            encoding="utf-8",
        )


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
    import tempfile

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


def _cmd_evaluate_speaker(args: argparse.Namespace) -> int:
    trials = load_trial_list(
        args.trials,
        dataset_root=args.root,
        limit=args.limit,
    )
    engine = VoiceprintEngine(
        EngineConfig(
            auto_download=not args.offline,
            num_threads=args.threads or 2,
            embedding_model=args.embedding_model,
            use_full_context_embedding=not args.no_full_context_embedding,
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
            "trial_coverage": (
                len(usable_trials) / len(trials) if trials else 0.0
            ),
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
        timeline = json.loads(Path(args.timeline).read_text(encoding="utf-8"))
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


def _cmd_diarize(args: argparse.Namespace) -> int:
    paths = ensure_models(
        args.models_dir,
        include_denoiser=False,
        include_semantic=False,
        include_diarization=True,
        include_eres2net=args.embedding == "eres2net_base",
        download=not args.offline,
    )
    assert paths.pyannote_segmentation is not None
    diarizer = SherpaDiarizer(
        paths.pyannote_segmentation,
        paths.speaker_model(args.embedding)[0],
        num_speakers=args.num_speakers,
        cluster_threshold=args.cluster_threshold,
        speaker_count_mode=args.speaker_count_mode,
        min_speaker_eigengap=args.min_speaker_eigengap,
        max_speakers=args.max_speakers,
        boundary_padding_seconds=args.boundary_padding,
        num_threads=args.threads or 2,
    )
    audio = load_audio(args.audio).samples
    result = diarizer.process(audio, diarizer.sample_rate)
    uri = Path(args.audio).stem
    lines = [
        f"SPEAKER {uri} 1 {segment.start:.3f} {segment.duration:.3f} <NA> <NA> "
        f"speaker_{segment.speaker:02d} <NA> <NA>"
        for segment in result.segments
    ]
    if args.rttm:
        target = Path(args.rttm).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    if args.json:
        payload: dict[str, Any] = {
            "speakers": result.num_speakers,
            "segments": [asdict(segment) for segment in result.segments],
        }
        if result.clustering is not None:
            payload["clustering"] = result.clustering
        _emit(
            payload,
            json_mode=True,
        )
    else:
        print(
            f"speakers={result.num_speakers} segments={len(result.segments)}"
            + (f" rttm={args.rttm}" if args.rttm else "")
        )
    return 0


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


def _cmd_profiles(args: argparse.Namespace) -> int:
    engine = _engine(args)
    if args.profiles_command == "list":
        profiles = engine.gallery.list_profiles()
        if args.json:
            _emit(profiles, json_mode=True)
        else:
            if not profiles:
                print("声纹库为空")
            for profile in profiles:
                threshold = (
                    "default"
                    if profile.threshold is None
                    else f"{profile.threshold:.3f}"
                )
                print(
                    f"{profile.profile_id:24s} {profile.display_name} "
                    f"samples={profile.sample_count} threshold={threshold} updated={profile.updated_at}"
                )
        return 0
    if args.profiles_command == "remove":
        engine.gallery.delete_profile(args.speaker)
        _emit({"removed": args.speaker}, json_mode=args.json)
        return 0
    if args.profiles_command == "rename":
        engine.gallery.rename_profile(args.speaker, args.name)
        _emit({"renamed": args.speaker, "display_name": args.name}, json_mode=args.json)
        return 0
    if args.profiles_command == "threshold":
        value = None if args.value.lower() == "default" else args.value
        engine.gallery.set_threshold(
            args.speaker, float(value) if value is not None else None
        )
        _emit({"speaker": args.speaker, "threshold": value}, json_mode=args.json)
        return 0
    return 1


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bvr",
        description="本地音频多轨分解与声纹识别：时间线、说话人轨、音乐与环境轨",
    )
    parser.add_argument("--version", action="version", version=f"BVR {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    models = subparsers.add_parser("models", help="查看或下载并校验 ONNX 模型")
    models_sub = models.add_subparsers(dest="models_command", required=True)
    status = models_sub.add_parser("status")
    status.add_argument("--models-dir", metavar="DIR")
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=_cmd_models)
    download = models_sub.add_parser("download")
    download.add_argument("--models-dir", metavar="DIR")
    download.add_argument("--no-denoiser", action="store_true")
    download.add_argument("--no-semantic", action="store_true")
    download.add_argument(
        "--voiceprint-only",
        action="store_true",
        help="只下载声纹验证所需模型，不下载日志/目标人声提取/音乐分离模型",
    )
    download.add_argument("--json", action="store_true")
    download.set_defaults(func=_cmd_models)

    analyze = subparsers.add_parser("analyze", help="检查人声、环境音污染和质量")
    analyze.add_argument("audio")
    analyze.add_argument("--json", action="store_true")
    _add_runtime_options(analyze)
    analyze.set_defaults(func=_cmd_analyze)

    decompose = subparsers.add_parser(
        "decompose", help="把混合音频分解为带标签、时间对齐的多轨工程"
    )
    decompose.add_argument("audio")
    decompose.add_argument("--out", required=True, help="输出项目目录")
    decompose.add_argument(
        "--gallery", metavar="DB", help="可选声纹库，用于给已注册说话人命名"
    )
    decompose.add_argument("--models-dir", metavar="DIR", help="本地模型缓存目录")
    decompose.add_argument(
        "--num-speakers", type=int, default=-1, help="已知说话人数；未知时使用 -1"
    )
    decompose.add_argument("--max-speakers", type=int, default=8)
    decompose.add_argument("--cluster-threshold", type=float, default=0.5)
    decompose.add_argument(
        "--speaker-count-mode",
        choices=SPEAKER_COUNT_MODES,
        default="adaptive",
        help="adaptive 自动估计说话人数；threshold 沿用固定阈值",
    )
    decompose.add_argument("--min-speaker-eigengap", type=float, default=0.01)
    decompose.add_argument(
        "--diarization-boundary-padding",
        type=float,
        default=0.25,
        metavar="SECONDS",
        help="向相邻空白扩展说话人边界的时长；0 关闭（默认 0.25 秒）",
    )
    decompose.add_argument(
        "--music-first-speaker-similarity",
        type=float,
        default=0.50,
        metavar="SCORE",
        help="音乐优先模式下归并同一说话人话轮的声纹余弦阈值（默认 0.50）",
    )
    decompose.add_argument(
        "--voiceprint-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
    )
    decompose.add_argument(
        "--diarization-embedding",
        choices=["campplus", "eres2net_base"],
        default="eres2net_base",
    )
    decompose.add_argument("--no-diarization", action="store_true")
    decompose.add_argument("--no-target-extraction", action="store_true")
    decompose.add_argument(
        "--no-blind-separation",
        action="store_true",
        help="关闭 SepFormer-Libri3Mix 盲分离前端，仅使用 VoxLock 剥离",
    )
    decompose.add_argument(
        "--continuous-sepformer-stems",
        action="store_true",
        help="保留 SepFormer 完整连续 stem，不做 VAD/串音遮罩（适合混响和噪声）",
    )
    decompose.add_argument("--no-blind-speakers", action="store_true")
    decompose.add_argument("--no-music", action="store_true")
    decompose.add_argument("--no-events", action="store_true")
    decompose.add_argument(
        "--no-full-context-embedding",
        action="store_true",
        help="禁用整段上下文嵌入，以兼容 v0.3.0 声纹库",
    )
    decompose.add_argument(
        "--no-extraction-consistency",
        action="store_true",
        help="关闭提取轨与声纹簇原型的一致性检查",
    )
    decompose.add_argument(
        "--no-crosstalk-gating",
        action="store_true",
        help="关闭按片段剔除低一致性串音区域的保护",
    )
    decompose.add_argument("--offline", action="store_true")
    decompose.add_argument("--threads", type=int, default=None)
    decompose.add_argument("--overwrite", action="store_true")
    decompose.add_argument("--json", action="store_true")
    decompose.set_defaults(func=_cmd_decompose)

    diarize = subparsers.add_parser("diarize", help="只运行说话人日志并输出 RTTM")
    diarize.add_argument("audio")
    diarize.add_argument("--rttm", metavar="FILE")
    diarize.add_argument("--num-speakers", type=int, default=-1)
    diarize.add_argument("--cluster-threshold", type=float, default=0.5)
    diarize.add_argument(
        "--speaker-count-mode",
        choices=SPEAKER_COUNT_MODES,
        default="adaptive",
    )
    diarize.add_argument("--min-speaker-eigengap", type=float, default=0.01)
    diarize.add_argument("--max-speakers", type=int, default=8)
    diarize.add_argument(
        "--boundary-padding",
        type=float,
        default=0.25,
        metavar="SECONDS",
        help="向相邻空白扩展说话人边界的时长；0 关闭（默认 0.25 秒）",
    )
    diarize.add_argument(
        "--embedding",
        choices=["campplus", "eres2net_base"],
        default="eres2net_base",
        help="日志聚类使用的说话人嵌入模型",
    )
    diarize.add_argument("--models-dir", metavar="DIR")
    diarize.add_argument("--offline", action="store_true")
    diarize.add_argument("--threads", type=int, default=None)
    diarize.add_argument("--json", action="store_true")
    diarize.set_defaults(func=_cmd_diarize)

    evaluate = subparsers.add_parser(
        "evaluate", help="运行分离、声纹 trial、日志等可复现评测"
    )
    evaluate_sub = evaluate.add_subparsers(dest="evaluate_command", required=True)
    separation = evaluate_sub.add_parser(
        "separation", help="评估带干净参考轨的 Libri2Mix 风格分离清单"
    )
    source = separation.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="JSONL: id, mixture, references")
    source.add_argument("--librimix-root", help="标准 LibriMix/SparseLibriMix 根目录")
    separation.add_argument("--subset", default="test")
    separation.add_argument("--mode", default="min")
    separation.add_argument("--limit", type=int, default=None)
    separation.add_argument("--no-audio-metrics", action="store_true")
    separation.add_argument("--models-dir", metavar="DIR")
    separation.add_argument("--offline", action="store_true")
    separation.add_argument("--threads", type=int, default=None)
    separation.add_argument("--out", metavar="JSON")
    separation.add_argument("--json", action="store_true")
    separation.set_defaults(func=_cmd_evaluate_separation)

    speaker_eval = evaluate_sub.add_parser(
        "speaker", help="用 VoxCeleb/CN-Celeb 风格 trial 列表计算 EER/minDCF"
    )
    speaker_eval.add_argument("trials", help="trial 列表：file1 file2 label")
    speaker_eval.add_argument("--root", help="相对音频路径的数据集根目录")
    speaker_eval.add_argument("--limit", type=int, default=None)
    speaker_eval.add_argument("--p-target", type=float, default=0.01)
    speaker_eval.add_argument(
        "--embedding-model",
        choices=SPEAKER_MODELS,
        default="eres2net_base",
    )
    speaker_eval.add_argument("--models-dir", metavar="DIR")
    speaker_eval.add_argument("--offline", action="store_true")
    speaker_eval.add_argument("--threads", type=int, default=None)
    speaker_eval.add_argument(
        "--no-full-context-embedding",
        action="store_true",
        help="禁用整段上下文嵌入，仅用逐段固定窗口评测",
    )
    speaker_eval.add_argument(
        "--room-responses",
        metavar="DIR",
        help="对唯一语音按排序后循环施加目录内 RIR，评测完整 BVR 链路的混响鲁棒性",
    )
    speaker_eval.add_argument(
        "--allow-rejections",
        action="store_true",
        help="跳过门控拒绝的语音及涉及它们的 trial，并在报告记录覆盖率",
    )
    speaker_eval.add_argument("--out", metavar="JSON")
    speaker_eval.add_argument("--json", action="store_true")
    speaker_eval.set_defaults(func=_cmd_evaluate_speaker)

    diarization = evaluate_sub.add_parser(
        "diarization", help="用 RTTM 或 timeline.json 计算 DER/JER"
    )
    diarization.add_argument("--reference", required=True, help="参考 RTTM")
    hypothesis = diarization.add_mutually_exclusive_group(required=True)
    hypothesis.add_argument("--hypothesis", help="系统 RTTM")
    hypothesis.add_argument("--timeline", help="bvr decompose 生成的 timeline.json")
    diarization.add_argument("--step", type=float, default=0.01)
    diarization.add_argument("--collar", type=float, default=0.0)
    diarization.add_argument("--ignore-overlap", action="store_true")
    diarization.add_argument("--out", metavar="JSON")
    diarization.add_argument("--json", action="store_true")
    diarization.set_defaults(func=_cmd_evaluate_diarization)

    enroll = subparsers.add_parser("enroll", help="注册说话人声纹")
    enroll.add_argument("speaker")
    enroll.add_argument("audio", nargs="+")
    enroll.add_argument("--name", help="显示名称")
    enroll.add_argument("--replace", action="store_true")
    enroll.add_argument("--threshold", type=float, default=None)
    enroll.add_argument("--json", action="store_true")
    _add_runtime_options(enroll)
    enroll.set_defaults(func=_cmd_enroll)

    identify = subparsers.add_parser("identify", help="从声纹库辨认说话人（开放集）")
    identify.add_argument("audio")
    identify.add_argument("--top-k", type=int, default=None)
    identify.add_argument("--threshold", type=float, default=None)
    identify.add_argument("--json", action="store_true")
    _add_runtime_options(identify)
    identify.set_defaults(func=_cmd_identify)

    verify = subparsers.add_parser("verify", help="验证音频是否属于指定说话人")
    verify.add_argument("speaker")
    verify.add_argument("audio")
    verify.add_argument("--threshold", type=float, default=None)
    verify.add_argument("--json", action="store_true")
    _add_runtime_options(verify)
    verify.set_defaults(func=_cmd_verify)

    profiles = subparsers.add_parser("profiles", help="管理已注册说话人")
    profiles_sub = profiles.add_subparsers(dest="profiles_command", required=True)
    profile_list = profiles_sub.add_parser("list")
    profile_list.add_argument("--json", action="store_true")
    _add_runtime_options(profile_list)
    profile_list.set_defaults(func=_cmd_profiles)
    profile_remove = profiles_sub.add_parser("remove")
    profile_remove.add_argument("speaker")
    profile_remove.add_argument("--json", action="store_true")
    _add_runtime_options(profile_remove)
    profile_remove.set_defaults(func=_cmd_profiles)
    profile_rename = profiles_sub.add_parser("rename")
    profile_rename.add_argument("speaker")
    profile_rename.add_argument("name")
    profile_rename.add_argument("--json", action="store_true")
    _add_runtime_options(profile_rename)
    profile_rename.set_defaults(func=_cmd_profiles)
    profile_threshold = profiles_sub.add_parser("threshold")
    profile_threshold.add_argument("speaker")
    profile_threshold.add_argument("value", help="0–1 的阈值，或 default")
    profile_threshold.add_argument("--json", action="store_true")
    _add_runtime_options(profile_threshold)
    profile_threshold.set_defaults(func=_cmd_profiles)

    calibrate = subparsers.add_parser(
        "calibrate", help="用带标签的同人/不同人配对校准阈值"
    )
    calibrate.add_argument("pairs", help="CSV: file_a,file_b,same")
    calibrate.add_argument("--target-far", type=float, default=0.01)
    calibrate.add_argument("--json", action="store_true")
    _add_runtime_options(calibrate)
    calibrate.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BvrError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
