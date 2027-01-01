"""多轨分解子命令，把混合音频拆成带标签、时间对齐的工程喵。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..decomposer import Decomposer, DecompositionConfig
from ..progress import StderrProgress
from ..timeline import TrackKind
from .common import _emit


def _cmd_decompose(args: argparse.Namespace) -> int:
    """执行 `bvr decompose`，把命令行选项映射成 `DecompositionConfig` 并输出工程摘要喵。"""
    # `--threads` 不给时默认 2 线程，够稳也不至于把机器吃满。
    config = DecompositionConfig(
        num_threads=args.threads or 2,
        auto_download=not args.offline,
        num_speakers=args.num_speakers,
        max_speakers=args.max_speakers,
        diarization_batch_size=args.diarization_batch_size,
        cluster_threshold=args.cluster_threshold,
        speaker_count_mode=args.speaker_count_mode,
        min_speaker_eigengap=args.min_speaker_eigengap,
        diarization_boundary_padding_seconds=args.diarization_boundary_padding,
        music_first_speaker_similarity=args.music_first_speaker_similarity,
        enable_diarization=not args.no_diarization,
        enable_target_extraction=not args.no_target_extraction,
        enable_blind_speaker_separation=not args.no_blind_separation,
        continuous_sepformer_stems=args.continuous_sepformer_stems,
        refine_crowded_speech=args.refine_crowded_speech,
        cinematic_vocals=args.cinematic_vocals,
        recover_dialogue_gaps=args.recover_dialogue_gaps,
        enable_blind_speaker_discovery=not args.no_blind_speakers,
        enable_music_separation=not args.no_music,
        enable_event_tracks=not args.no_events,
        separator_device=args.separator_device,
        single=args.single,
        voiceprint_model=args.voiceprint_model,
        identity_review=args.identity_review,
        gallery_guided=args.gallery_guided,
        diarization_embedding=args.diarization_embedding,
        use_full_context_embedding=not args.no_full_context_embedding,
        legacy_raw_context=args.legacy_raw_context,
        enforce_extraction_consistency=not args.no_extraction_consistency,
        enable_background_reduction=not args.no_background_reduction,
        enable_crosstalk_gating=not args.no_crosstalk_gating,
        overwrite=args.overwrite,
    )
    # 终端里默认显示单行进度；管道或重定向时保持安静，除非显式加了 --progress喵。
    reporter = StderrProgress() if args.progress or sys.stderr.isatty() else None
    try:
        decomposer = Decomposer(
            config,
            models_dir=args.models_dir,
            gallery_path=args.gallery,
            progress=reporter,
        )
        project = decomposer.decompose(args.audio, args.out)
    finally:
        if reporter is not None:
            reporter.close()
    if args.json:
        _emit(project.to_dict(), json_mode=True)
        return 0
    # 文本模式只统计两类轨道的数量：语音轨单独算，其余归为背景/事件。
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
