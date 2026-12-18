"""CLI command for standalone speaker diarization."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..audio import load_audio
from ..models import ensure_models
from ..separation import SherpaDiarizer
from .common import _emit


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
