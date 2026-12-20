"""Export a blind two-source WSJ0-2Mix baseline for comparison with BVR projects."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from bvr.audio import load_audio
from bvr.separation.sepformer import SepFormerSeparator
from bvr.timeline import RenderMode, TimelineClip, TimelineProject, Track, TrackKind

_REVISION = "3a2826343a10e2d2e8a75f79aeab5ff3a2473531"
_SHA256 = {
    "hyperparams.yaml": "939c86a8d36c52ae148859de34a3e7b984f4b576213957bdba09462cc88168bf",
    "encoder.ckpt": "3139bb880b29ea77ae8a168b8f2ad6e8eb5c2c0904289676c223d0e93cd2a35d",
    "decoder.ckpt": "abea1a2d41151331b4c36071d1b3205aed940a189721f008b12a703e9c63e7e4",
    "masknet.ckpt": "57dd5f49bf21c5a2101bb4e46648d05d34d517a59e26f0b06646d0bebe8214c7",
}


class WSJ02Mix(SepFormerSeparator):
    num_sources = 2


def render(source: Path, output: Path, model: Path) -> None:
    for name, expected in _SHA256.items():
        with (model / name).open("rb") as asset:
            if hashlib.file_digest(asset, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint checksum mismatch for {name}")
    separator = WSJ02Mix(model)
    rate = separator.sample_rate
    mix = load_audio(source, target_rate=rate).samples
    channels = np.stack(separator.separate(mix))
    # Model gains and polarity are arbitrary. Fit both against the mixture alone.
    gains = np.linalg.lstsq(channels.T.astype(np.float64), mix, rcond=1e-5)[0]
    channels *= gains[:, None]
    channels *= min(1.0, 0.99 / max(1e-12, float(np.max(np.abs(channels)))))
    duration = round(1000 * len(mix) / rate)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        project = Path(staging) / "project"
        project.mkdir()
        tracks = []
        for index, samples in enumerate((mix, *channels)):
            master = index == 0
            key = "master" if master else f"speech.speaker_{index:02}"
            path = key + ".wav"
            sf.write(
                project / path, samples, rate, subtype="PCM_24" if master else "FLOAT"
            )
            tracks.append(
                Track(
                    track_id=key,
                    kind=TrackKind.MASTER if master else TrackKind.SPEECH,
                    label=key,
                    file=path,
                    sample_rate=rate,
                    channels=1,
                    duration_ms=duration,
                    render_mode=RenderMode.ORIGINAL_MASTER
                    if master
                    else RenderMode.SEPARATED_STEM,
                    clips=(TimelineClip(0, duration),),
                    models=() if master else ("sepformer-wsj02mix",),
                )
            )
        timeline = TimelineProject(
            source_name=source.name,
            duration_ms=duration,
            sample_rate=rate,
            tracks=tuple(tracks),
            models=("sepformer-wsj02mix",),
            metadata={"model_revision": _REVISION, "evaluation_baseline": True},
        )
        (project / "timeline.json").write_text(
            json.dumps(timeline.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        project.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="use a local WSJ0-2Mix checkpoint"
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    checkpoint = args.checkpoint
    if checkpoint is None:
        from huggingface_hub import snapshot_download

        checkpoint = Path(
            snapshot_download(
                "speechbrain/sepformer-wsj02mix",
                revision=_REVISION,
                allow_patterns=list(_SHA256),
            )
        )
    render(args.mixture, args.output, checkpoint)


if __name__ == "__main__":
    main()
